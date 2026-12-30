"""Verify first-round files and derive seed-level, selection and cutoff diagnostics."""

import argparse
import csv
import json

import numpy as np
import lv_dataset as ds
import lotka_volterra as lv


def check(d, name, seed, cfg):
    n = len(d["z"])
    ok = d["success"]
    assert n <= max(cfg["fixed"], cfg["cap"])
    assert np.all(d["master_seed"] == seed) and np.all(d["support"] == name)
    assert np.all(d["iteration"] == 1)
    np.testing.assert_equal(d["times"], lv.TIMES)
    np.testing.assert_equal(d["stream_id"], np.arange(n))
    assert np.all(d["seconds"] >= 0) and np.isfinite(d["seconds"]).all()
    assert d["paths"].shape == (n, 151, 2) and d["summaries"].shape == (n, 9)
    hits = np.flatnonzero(ok)
    stop = min(cfg["cap"], hits[cfg["target"]-1]+1 if len(hits) >= cfg["target"] else cfg["cap"])
    assert n == max(stop, cfg["fixed"])
    np.testing.assert_equal(d["A"], np.arange(n) < stop)
    np.testing.assert_equal(d["B"], np.arange(n) < cfg["fixed"])
    np.testing.assert_equal(ok, d["failure"] == "")
    assert np.isin(d["failure"][~ok], ds.FAILURES).all()
    assert np.isnan(d["summaries"][~ok]).all()
    assert np.isfinite(d["summaries"][ok]).all()
    assert (d["paths"][ok] >= 0).all()
    assert (d["events"][d["failure"] == "event_limit"] == cfg["guard"]).all()
    assert (d["events"] <= cfg["guard"]).all()
    lo, hi = np.array(cfg["supports"][name]).T
    unit = np.array([ds.stream(seed, i, "proposal").random(4) for i in range(n)])
    np.testing.assert_allclose(d["z"], lo + unit*(hi-lo))
    np.testing.assert_allclose(d["log_q"], -np.log(np.prod(hi-lo)))
    np.testing.assert_allclose(d["rates"], np.exp(d["z"]))
    for i in hits:
        np.testing.assert_allclose(d["summaries"][i], lv.summaries(d["paths"][i]))
    for col, key in enumerate(["predator_extinct", "prey_extinct"]):
        np.testing.assert_equal(d[key][ok], (d["paths"][ok, :, col] == 0).any(1))
    # Replay one success and one failure when present, including the partial path.
    for indices in [hits, np.flatnonzero(~ok)]:
        for i in indices[:1]:
            result = ds.execute(d["z"][i], ds.stream(seed, int(i), "simulation"), cfg["guard"])
            for key in result:
                if key != "seconds":
                    np.testing.assert_equal(d[key][i], result[key])
    return int(bool(len(hits))) + int(not ok.all())


def summarize(rows):
    out = []
    for p in "AB":
        for name in ds.BOXES:
            group = [r for r in rows if r["protocol"] == p and r["support"] == name]
            r = dict(protocol=p, support=name, seeds=len(group))
            for key in list(group[0])[3:]:
                if group[0][key] == "":
                    continue
                v = np.array([a[key] for a in group])
                if key not in ("rate", "ms_per_attempt"):
                    r[key+"_total"] = v.sum()
                r[key+"_mean"] = v.mean()
                r[key+"_sd"] = v.std(ddof=1) if len(v) > 1 else ""
            r["short_runs"] = sum(bool(a["shortfall"]) for a in group)
            out.append(r)
    return out


def audit(root):
    cfg = json.loads((root/"configs/run.json").read_text())
    folder = root/"metrics"
    rows, selection, guards, ids = [], [], [], set()
    details, stats = [], []
    replays = 0
    for seed in range(cfg["seed"], cfg["seed"]+cfg["seeds"]):
        for name in ds.BOXES:
            d = ds.load(root/"datasets"/f"{name}-{seed}.npz")
            replays += check(d, name, seed, cfg)
            for uid in d["attempt_id"]:
                assert uid not in ids
                ids.add(uid)
            rows.extend(ds.metrics(d, p, cfg["target"]) for p in "AB")
            b = d["B"]
            ok, z = d["success"][b], d["z"][b]
            limit = d["failure"][b] == "event_limit"
            times = d["seconds"][b]
            details.append(dict(support=name, seed=seed, success_s=times[ok].sum(),
                failed_s=times[~ok].sum(), events=d["events"][b].sum(),
                valid_prey_zero_at_first_record=(ok & (d["paths"][b, 1, 1] == 0)).sum()))
            for feature, v in zip(lv.FEATURES, d["summaries"][b][ok].T):
                stats.append(dict(support=name, seed=seed, feature=feature, n=len(v),
                    mean=v.mean() if len(v) else "", median=np.median(v) if len(v) else "",
                    sd=v.std(ddof=1) if len(v)>1 else ""))
            for j, (lo, hi) in enumerate(ds.BOXES[name]):
                v = z[:, j]
                low, high = v < lo+.25*(hi-lo), v >= lo+.75*(hi-lo)
                selection.append(dict(support=name, seed=seed, coordinate=j+1,
                    mean=v.mean(), valid_mean=v[ok].mean() if ok.any() else "",
                    low_limit=(low & limit).sum(), high_limit=(high & limit).sum(),
                    low_n=low.sum(), low_fail=(low & ~ok).sum(),
                    high_n=high.sum(), high_fail=(high & ~ok).sum()))
            for guard in sorted({cfg["guard"]//4, cfg["guard"]//2, cfg["guard"]}):
                kept = ok & (d["events"][b] <= guard)
                guards.append(dict(support=name, seed=seed, guard=guard, retained=kept.sum(),
                                   rate=kept.mean()))
    with (folder/"seeds.csv").open() as f:
        assert list(csv.DictReader(f)) == [{k: str(v) for k,v in row.items()} for row in rows]
    costs = json.loads((root/"logs/timing.json").read_text())
    assert costs["unique_attempts"] == len(ids)
    ds.write_csv(folder/"costs.csv", details)
    ds.write_csv(folder/"features.csv", stats)
    ds.write_csv(folder/"summary.csv", summarize(rows))
    ds.write_csv(folder/"selection.csv", selection)
    ds.write_csv(folder/"guard.csv", guards)
    print(len(ids), "unique attempts verified,", replays, "replays passed")
    for name in ds.BOXES:
        s = [a for a in selection if a["support"] == name]
        print(name, "cutoff counts", [sum(a["retained"] for a in guards if a["support"] == name
              and a["guard"] == g) for g in sorted(set(a["guard"] for a in guards))])
        for j in range(1, 5):
            group = [a for a in s if a["coordinate"] == j]
            print(j, "low/high failures and attempts", *[sum(a[k] for a in group)
                    for k in ("low_fail","low_n","high_fail","high_n")])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=ds.Path, default=ds.ROOT)
    audit(parser.parse_args().output)
