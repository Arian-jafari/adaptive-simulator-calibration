"""Exploratory offline analysis. Run beside run_stage8.py; only NumPy required.
A row is a shared initialization. Folds hold out physical cases. The second
selection analysis also excludes the test box from training. No tuning.
"""

import argparse, csv, json, itertools, hashlib
from pathlib import Path
import numpy as np

BOX = ["inside", "mild", "original"]
GP = ["GP-Weighted1", "GP-LCB"]
FEATURES = ["fail", "log_q10", "log_median", "log_iqr", "elite_shift", "edge_excess"]


def check(condition, message):
    if not condition:
        raise ValueError(str(message))


def write(p, rows):
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def load(p):
    with np.load(p, allow_pickle=False) as a:
        return a["z"].astype(float), a["d"].astype(float)


def features(z, d, lo, hi):
    # Shift and marginal edge fractions relative to the entire initial design.
    x = (z - lo) / (hi - lo)
    check(
        np.isfinite(x).all() and x.min() >= -1e-7 and x.max() <= 1 + 1e-7,
        "initial design outside box",
    )
    good = np.isfinite(d)
    check(good.sum() >= 10 and (d[good] >= 0).all(), "invalid initial discrepancies")
    q = np.quantile(np.log1p(d[good]), [0.1, 0.25, 0.5, 0.75])
    elite = x[good][np.argsort(d[good])[:10]]

    def boundary(a):
        return np.r_[(a <= 0.1).mean(0), (a >= 0.9).mean(0)]

    return [
        1 - good.mean(),
        q[0],
        q[2],
        q[3] - q[1],
        np.linalg.norm(elite.mean(0) - x.mean(0)),
        max(boundary(elite) - boundary(x)),
    ]


def read(root):
    a = root / "stage8-generalization"
    b = root / "stage9-gp"
    cfg = json.loads((a / "config.json").read_text())
    hashes = json.loads((b / "config.json").read_text())
    check(
        hashlib.sha256((a / "config.json").read_bytes()).hexdigest()
        == hashes["config"],
        "Stage 8 config mismatch",
    )
    rows = []
    for case, box, r, seed in itertools.product(range(1, 4), BOX, range(3), range(2)):
        rel = Path(f"case-{case}") / box / f"ref{r}-seed{seed}"
        lo, hi = np.asarray(cfg["boxes"][box], float)
        truth = np.log(cfg["rates"][case - 1])
        outside = int(np.any((truth < lo) | (truth > hi)))
        check(outside == int(box != "inside"), rel)
        initial = rel / "shared-initial.npz"
        check(
            hashlib.sha256((a / initial).read_bytes()).hexdigest()
            == hashes[str(initial)],
            initial,
        )
        z, d = load(a / initial)
        check(z.shape == (125, 4) and d.shape == (125,), initial)
        row = dict(case=case, box=box, reference=r, seed=seed, outside=outside)
        row.update(zip(FEATURES, features(z, d, lo, hi)))
        for m in GP:
            p = b / rel / m
            v = json.loads((p / "final.json").read_text())
            check(
                (
                    v["reference"],
                    v["seed"],
                    v["method"],
                    v["attempts"],
                    v["predictive_attempts"],
                )
                == (r, seed, m, 625, 50),
                p,
            )
            zz, dd = load(p / "accumulated.npz")
            check(
                zz.shape == (625, 4)
                and dd.shape == (625,)
                and np.array_equal(z, zz[:125])
                and np.array_equal(d, dd[:125], equal_nan=True),
                p,
            )
            new = dd[125:250]
            check(np.isfinite(new).sum() >= 10, p)
            row[m + "_round2"] = np.sort(new[np.isfinite(new)])[:10].mean()
            row[m + "_round2_fail"] = 1 - np.isfinite(new).mean()
            _, pd = load(p / "predictive.npz")
            good = np.isfinite(pd)
            check(
                pd.shape == (50,)
                and good.any()
                and np.isclose(pd[good].mean(), v["predictive"])
                and np.isclose(1 - good.mean(), v["predictive_failure"]),
                p,
            )
            row[m + "_final"] = pd[good].mean()
            row[m + "_final_fail"] = 1 - good.mean()
        rows.append(row)
    return rows


def ridge(x, y, train, test):
    # Fixed penalty in mean squared loss, unpenalized intercept.
    a = x[train]
    b = y[train]
    sd = a.std(0)
    sd[sd < 1e-9] = 1
    u = (a - a.mean(0)) / sd
    w = np.linalg.solve(u.T @ u + len(a) * np.eye(x.shape[1]), u.T @ (b - b.mean(0)))
    return b.mean(0) + (x[test] - a.mean(0)) / sd @ w


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results", type=Path, default=Path(__file__).resolve().parent / "results"
    )
    root = parser.parse_args().results
    rows = read(root)
    out = root / "stage10-diagnostics"
    out.mkdir(exist_ok=True)
    write(out / "features_and_outcomes.csv", rows)

    def col(k):
        return np.array([r[k] for r in rows])

    x = np.column_stack([col(k) for k in FEATURES])
    case = col("case")
    box = col("box")
    idx = np.arange(len(rows))
    preds = [
        {k: r[k] for k in ["case", "box", "reference", "seed", "outside"]} for r in rows
    ]
    detection = []
    selection = []
    for task, y in [
        ("outside", col("outside")),
        ("box", np.array([BOX.index(k) for k in box])),
    ]:
        n = y.max() + 1
        targets = np.eye(n)[y]
        for name, xx in [
            ("constant", x[:, :0]),
            ("failure_only", x[:, :1]),
            ("discrepancy_only", x[:, 1:4]),
            ("all", x),
        ]:
            pred = np.zeros_like(y)
            for c in [1, 2, 3]:
                test = case == c
                if name == "constant":
                    pred[test] = 1 if task == "outside" else 0
                else:
                    # Equal class importance for binary detection.
                    scores = ridge(xx, targets, ~test, test)
                    if task == "outside":
                        pred[test] = scores[:, 1] > targets[~test, 1].mean()
                    else:
                        pred[test] = scores.argmax(1)
            for i in idx:
                preds[i][task + "_" + name] = pred[i]
            for c in [0, 1, 2, 3]:
                mask = (case == c) if c else case > 0
                rec = [(pred[mask & (y == j)] == j).mean() for j in range(n)]
                detection.append(
                    dict(
                        task=task,
                        features=name,
                        case=c,
                        accuracy=(pred[mask] == y[mask]).mean(),
                        balanced_accuracy=np.mean(rec),
                        recall_0=rec[0],
                        recall_1=rec[1],
                        recall_2=rec[2] if n == 3 else "",
                    )
                )
            print(
                task,
                name,
                "balanced accuracy",
                round(detection[-4]["balanced_accuracy"], 4),
            )
    for endpoint in ["final", "round2"]:
        losses = np.column_stack([col(m + "_" + endpoint) for m in GP])
        failures = np.column_stack([col(m + "_" + endpoint + "_fail") for m in GP])
        delta = losses[:, 0] - losses[:, 1]
        policies = {GP[0]: np.zeros(len(rows), int), GP[1]: np.ones(len(rows), int)}
        for name in ["training_mean", "diagnostics", "unseen_case_and_box"]:
            scores = np.zeros(len(rows))
            for i in idx:
                train = case != case[i]
                if name == "unseen_case_and_box":
                    train &= box != box[i]
                scores[i] = (
                    delta[train].mean()
                    if name == "training_mean"
                    else ridge(x, delta, train, i)
                )
            policies[name] = (scores > 0).astype(int)
        policies["hindsight_only"] = losses.argmin(1)
        print("\n", endpoint, "lower is better")
        for name, choice in policies.items():
            loss = losses[idx, choice]
            for i in idx:
                preds[i][endpoint + "_" + name] = GP[choice[i]]
                preds[i][endpoint + "_" + name + "_loss"] = loss[i]
            for c in [0, 1, 2, 3]:
                mask = (case == c) if c else case > 0
                selection.append(
                    dict(
                        endpoint=endpoint,
                        policy=name,
                        case=c,
                        mean_loss=loss[mask].mean(),
                        failure=failures[idx, choice][mask].mean(),
                        weighted_count=int((choice[mask] == 0).sum()),
                        n=int(mask.sum()),
                        minus_weighted=(loss - losses[:, 0])[mask].mean(),
                        minus_lcb=(loss - losses[:, 1])[mask].mean(),
                    )
                )
            print(
                f"{name:24} {loss.mean():.5f}  failure {failures[idx,choice].mean():.2%}"
            )
    write(out / "detection.csv", detection)
    write(out / "selection.csv", selection)
    write(out / "held_out_predictions.csv", preds)
    print("54 starts, 9 reference trajectories, 3 cases. Case 0 = pooled. Files:", out)


if __name__ == "__main__":
    main()
