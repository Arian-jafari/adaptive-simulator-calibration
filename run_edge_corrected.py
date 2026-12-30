"""
Proposal-corrected EDGE with defensive global exploration.

Uses the existing MDNN, simulator, summaries and evaluation
interfaces. The fixed reference prior is uniform over GLOBAL.

Initial misspecified samples initialize the MDNN.
Subsequent training uses accumulated importance-weighted
samples from globally supported proposals.
"""

import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.special import logsumexp

import lv_dataset as ds
from joint_sampling import GLOBAL, INITIAL, N, rng
from run_joint_recovery import collect
from mdnn import MDNN, torch


DELTA = 0.1
TAU = 0.005
ETA = 0.2

EPSILON = 0.2
MASTER = 39001


def bounds(domain):
    return tuple(
        np.array(np.broadcast_to(b, 4), dtype=float)
        for b in domain.bounds
    )


def inside(z, lo, hi):
    return np.all((z >= lo) & (z <= hi), axis=-1)


def uniform_log_prob(z, lo, hi):
    result = np.full(len(z), -np.inf)
    result[inside(z, lo, hi)] = -np.log(hi - lo).sum()
    return result


def fit_mdnn(z, x, weights, seed, model=None):
    """
    Fit conditional density using importance-weighted NLL.

    Keep the initial preprocessing fixed after initialization.
    """

    torch.manual_seed(seed)

    valid = (
        np.isfinite(z).all(axis=1)
        & np.isfinite(x).all(axis=1)
        & np.isfinite(weights)
        & (weights > 0)
    )

    z = z[valid]
    x = x[valid]
    weights = weights[valid]

    if len(z) < 12:
        raise RuntimeError("Insufficient positive-weight data.")

    order = np.random.default_rng(seed).permutation(len(z))

    nval = max(5, int(0.15 * len(z)))

    val = torch.tensor(order[:nval])
    train = torch.tensor(order[nval:])

    zt = torch.tensor(z, dtype=torch.float32)
    xt = torch.tensor(x, dtype=torch.float32)
    wt = torch.tensor(weights, dtype=torch.float32)

    if model is None:
        model = MDNN(log1p=True)
        model.fit_scaler(xt[train], zt[train])

    # Normalize training weights globally rather than
    # independently within every minibatch.
    wt = wt / wt[train].mean()

    opt = torch.optim.Adam(
        model.parameters(),
        lr=1e-3
    )

    best = np.inf
    state = None
    wait = 0

    for _ in range(300):

        model.train()

        shuffled = train[torch.randperm(len(train))]

        for batch in shuffled.split(64):

            logp = model(xt[batch]).log_prob(zt[batch])
            loss = -(wt[batch] * logp).mean()

            opt.zero_grad()
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 5.0
            )

            opt.step()

        model.eval()

        with torch.no_grad():

            logp = model(xt[val]).log_prob(zt[val])

            score = (
                -(wt[val] * logp).sum()
                / wt[val].sum()
            ).item()

        if np.isfinite(score) and score < best:

            best = score
            wait = 0

            state = {
                k: v.detach().clone()
                for k, v in model.state_dict().items()
            }

        else:
            wait += 1

        if wait >= 30:
            break

    if state is None:
        raise RuntimeError("MDNN training failed.")

    model.load_state_dict(state)
    model.eval()

    return model


@torch.no_grad()
def posterior_draws(model, ref, seed, count=50000):

    ref_tensor = torch.tensor(
        ref[None],
        dtype=torch.float32
    )

    q = model(ref_tensor)

    draws = q.sample(count, seed)[:, 0].cpu().numpy()

    return draws.astype(float)


@torch.no_grad()
def posterior_log_prob(model, ref, z):

    ref_tensor = torch.tensor(
        ref[None],
        dtype=torch.float32
    )

    q = model(ref_tensor)

    zt = torch.tensor(z, dtype=torch.float32)

    result = q.log_prob(zt).cpu().numpy().reshape(-1)

    if len(result) != len(z):
        raise RuntimeError("Unexpected MDNN log_prob shape.")

    return result.astype(float)


def edge(draws, lo, hi, fractional=False):
    """
    Apply Algorithm 2.

    Absolute zones follow the pseudocode.
    Fractional zones follow the accompanying prose.

    Edge masses use one-dimensional marginal intervals.
    """

    width = hi - lo

    if fractional:
        zone = DELTA * width
    else:
        zone = np.minimum(DELTA, width)

    left_mass = (
        (draws >= lo)
        & (draws <= lo + zone)
    ).mean(axis=0)

    right_mass = (
        (draws <= hi)
        & (draws >= hi - zone)
    ).mean(axis=0)

    # Also record masses under clipping for diagnosis.
    clipped = np.clip(draws, lo, hi)

    clipped_left = (
        clipped <= lo + zone
    ).mean(axis=0)

    clipped_right = (
        clipped >= hi - zone
    ).mean(axis=0)

    global_lo, global_hi = bounds(GLOBAL)

    new_lo = np.where(
        left_mass > TAU,
        np.maximum(lo - ETA * width, global_lo),
        lo
    )

    new_hi = np.where(
        right_mass > TAU,
        np.minimum(hi + ETA * width, global_hi),
        hi
    )

    diagnostics = {
        "left_mass": left_mass,
        "right_mass": right_mass,
        "clipped_left_mass": clipped_left,
        "clipped_right_mass": clipped_right,
    }

    return new_lo, new_hi, diagnostics


def sample_proposal(model, ref, lo, hi, key):

    global_lo, global_hi = bounds(GLOBAL)

    n_global = int(round(EPSILON * N))
    n_edge = N - n_global

    generator = rng(key, 6)

    seed = int(generator.integers(2**31))

    raw = posterior_draws(
        model, ref, seed, count=n_edge
    )

    clipped = np.clip(raw, lo, hi)

    # Clipping introduces singular boundary mass.
    boundary_atom = np.any(
        (raw < lo) | (raw > hi),
        axis=1
    )

    exploration = generator.uniform(
        global_lo,
        global_hi,
        size=(n_global, 4)
    )

    z = np.vstack((clipped, exploration))

    atoms = np.r_[
        boundary_atom,
        np.zeros(n_global, dtype=bool)
    ]

    log_prior = uniform_log_prob(
        z, global_lo, global_hi
    )

    # Continuous part of the clipped Gaussian mixture:
    # its density equals the original Gaussian mixture
    # inside the clipping rectangle.
    log_edge = posterior_log_prob(model, ref, z)

    log_edge[~inside(z, lo, hi)] = -np.inf

    # Use actual allocation rather than requested fraction.
    epsilon = n_global / N

    log_proposal = logsumexp(
        np.vstack((
            np.log1p(-epsilon) + log_edge,
            np.log(epsilon) + log_prior
        )),
        axis=0
    )

    weights = np.exp(log_prior - log_proposal)

    # Continuous target measure assigns no mass
    # to singular boundary atoms.
    weights[atoms] = 0.0

    # Continuous density is not a valid density value
    # for the atom component.
    log_proposal[atoms] = np.nan

    return z, weights, log_proposal, atoms


def select_distinct(z, d, count=5):

    selected = []
    seen = set()

    for i in np.argsort(d):

        if not np.isfinite(d[i]):
            continue

        candidate_key = tuple(z[i])

        if candidate_key in seen:
            continue

        selected.append(z[i])
        seen.add(candidate_key)

        if len(selected) == count:
            break

    return np.asarray(selected)


def worker(job):

    source, out, r, s, rounds, ref, scale, fractional = job

    torch.set_num_threads(1)

    folder = out / f"ref{r}-seed{s}"
    folder.mkdir(parents=True, exist_ok=True)

    first = ds.load(
        source / f"ref{r}-seed{s}" / "Fixed-1.npz"
    )

    z = first["z"].copy()
    d = first["d"].copy()
    x = first["summaries"].copy()

    lo, hi = bounds(INITIAL)

    initial_valid = np.isfinite(d)

    model = fit_mdnn(
        z[initial_valid],
        x[initial_valid],
        np.ones(initial_valid.sum()),
        seed=int(rng((MASTER, r, s, 1), 4).integers(2**31))
    )

    # Initial data cannot independently represent the
    # complete global reference prior.
    weighted_z = []
    weighted_x = []
    weighted_w = []

    for j in range(2, rounds + 1):

        key = (MASTER, r, s, j)

        seed = int(rng(key, 4).integers(2**31))

        draws = posterior_draws(model, ref, seed)

        old_lo = lo.copy()
        old_hi = hi.copy()

        lo, hi, diagnostics = edge(
            draws,
            lo,
            hi,
            fractional=fractional
        )

        picks, weights, log_q, atoms = sample_proposal(
            model, ref, lo, hi, key
        )

        data = collect(
            picks, key, 10, ref, scale
        )

        valid = (
            np.isfinite(data["d"])
            & np.isfinite(data["summaries"]).all(axis=1)
            & (weights > 0)
        )

        weighted_z.append(picks[valid])
        weighted_x.append(data["summaries"][valid])
        weighted_w.append(weights[valid])

        z = np.vstack((z, picks))
        d = np.r_[d, data["d"]]
        x = np.vstack((x, data["summaries"]))

        all_weights = np.concatenate(weighted_w)

        if len(all_weights) < 12:
            raise RuntimeError("Insufficient valid weighted samples.")

        ess = (
            all_weights.sum() ** 2
            / np.square(all_weights).sum()
        )

        model = fit_mdnn(
            np.concatenate(weighted_z),
            np.concatenate(weighted_x),
            all_weights,
            seed=seed,
            model=model
        )

        candidates = select_distinct(z, d, count=5)

        # Retain the existing independent evaluation budget.
        ev = collect(
            np.repeat(candidates, 5, axis=0),
            key,
            11,
            ref,
            scale
        )

        path = folder / f"EDGE-Corrected-{j}.npz"

        np.savez_compressed(
            path,
            **data,
            lo=lo,
            hi=hi,
            old_lo=old_lo,
            old_hi=old_hi,
            importance_weights=weights,
            log_proposal=log_q,
            boundary_atoms=atoms,
            ess=ess,
            **diagnostics,
            **{
                "eval_" + k: v
                for k, v in ev.items()
            }
        )

        torch.save(
            model.state_dict(),
            folder / f"model-{j}.pt"
        )

        print(
            f"ref={r} seed={s} round={j} "
            f"ESS={ess:.1f} "
            f"atoms={atoms.mean():.1%} "
            f"failure={1-np.isfinite(data['d']).mean():.1%}",
            flush=True
        )

    return f"Completed reference {r}, seed {s}"


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--fractional", action="store_true")
    parser.add_argument("--workers", type=int, default=7)

    parser.add_argument(
        "--source",
        type=Path,
        default=Path("results/my-full-run")
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/stage3-edge-corrected")
    )

    args = parser.parse_args()

    nr, ns, rounds = (
        (1, 1, 3) if args.smoke else (5, 3, 5)
    )

    if args.output.exists():
        raise FileExistsError(
            f"Choose a new output directory: {args.output}"
        )

    scale = ds.load(
        args.source / "scaler.npz"
    )["scale"]

    files = sorted(
        args.source.glob("observation-*.npz"),
        key=lambda f: int(f.stem.split("-")[1])
    )

    refs = [
        o["summaries"]
        for o in map(ds.load, files)
        if o["success"]
    ]

    jobs = [
        (
            args.source,
            args.output,
            r,
            s,
            rounds,
            refs[r],
            scale,
            args.fractional
        )
        for r in range(nr)
        for s in range(ns)
    ]

    with ProcessPoolExecutor(args.workers) as pool:
        for message in pool.map(worker, jobs):
            print(message, flush=True)


if __name__ == "__main__":
    main()