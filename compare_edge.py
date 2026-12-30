"""Compare saved joint-recovery and EDGE runs without running simulations."""
import argparse
import csv
from pathlib import Path
import numpy as np
from scipy.stats import t
import lv_dataset as ds
from lotka_volterra import RATES

METHODS = ('Global', 'MLP', 'KAN', 'EDGE')
METRICS = ('best', 'top10', 'predictive', 'error', 'fail_rate')
TRUTH = np.log(RATES)


def finite_mean(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(x.mean()) if x.size else np.nan


def metrics(rounds):
    z = np.vstack([a['z'] for a in rounds])
    d = np.concatenate([np.asarray(a['d']).reshape(-1) for a in rounds])
    if len(z) != len(d) or not len(d):
        raise ValueError('Invalid search data dimensions')
    ids = np.flatnonzero(np.isfinite(d))
    ids = ids[np.argsort(d[ids])]
    ev = np.asarray(rounds[-1].get('eval_d', []), float).reshape(-1)
    return dict(best=float(d[ids[0]]) if ids.size else np.nan,
                top10=finite_mean(d[ids[:10]]), predictive=finite_mean(ev),
                error=float(np.linalg.norm(z[ids[0]]-TRUTH)) if ids.size else np.nan,
                fail_rate=1-len(ids)/len(d), search_attempts=len(d),
                eval_attempts=sum(np.asarray(a.get('eval_d', [])).size for a in rounds),
                eval_fail_rate=1-np.isfinite(ev).mean() if ev.size else np.nan,
                successful_search=len(ids), final_eval_attempts=ev.size)


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=Path('results/my-full-run'))
    p.add_argument('--edge', type=Path, default=Path('results/stage3-edge'))
    p.add_argument('--output', type=Path, default=Path('results/edge-comparison'))
    p.add_argument('--refs', type=int, default=5)
    p.add_argument('--seeds', type=int, default=3)
    p.add_argument('--rounds', type=int, default=5)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--no-plots', action='store_true')
    a = p.parse_args()
    if a.smoke: a.refs, a.seeds, a.rounds = 1, 1, 3
    if min(a.refs, a.seeds, a.rounds) < 1: p.error('Counts must be positive')
    rows = []
    for r in range(a.refs):
        for s in range(a.seeds):
            folder = f'ref{r}-seed{s}'
            first = ds.load(a.source/folder/'Fixed-1.npz')
            budgets = {}
            for m in METHODS:
                root = a.edge if m == 'EDGE' else a.source
                history = [first]
                for j in range(1, a.rounds+1):
                    if j > 1:
                        path = root/folder/f'{m}-{j}.npz'
                        if not path.is_file(): raise FileNotFoundError(path)
                        history.append(ds.load(path))
                    v = metrics(history)
                    budget = (v['search_attempts'], v['eval_attempts'])
                    if j in budgets and budget != budgets[j]:
                        raise ValueError(f'Unequal budgets: {folder} {m} round {j}: {budget} vs {budgets[j]}')
                    budgets[j] = budget
                    rows.append(dict(method=m, reference=r, seed=s, round=j, **v))
    a.output.mkdir(parents=True, exist_ok=True)
    write_csv(a.output/'per_run_round.csv', rows)
    # Equal weighting of references; do not silently discard failed seeds.
    def ref_values(m, j, metric):
        return np.array([np.mean([x[metric] for x in rows if x['method']==m and x['round']==j and x['reference']==r]) for r in range(a.refs)])
    summary = []
    for j in range(1, a.rounds+1):
        for m in METHODS:
            v = {k: finite_mean(ref_values(m,j,k)) for k in METRICS}
            counts = {k+'_valid_refs': int(np.isfinite(ref_values(m,j,k)).sum()) for k in METRICS}
            subset = [x for x in rows if x['method']==m and x['round']==j]
            summary.append(dict(method=m, round=j, search_attempts=finite_mean([x['search_attempts'] for x in subset]), eval_attempts=finite_mean([x['eval_attempts'] for x in subset]), **v, **counts))
    write_csv(a.output/'summary.csv', summary)
    print('method ' + ' '.join(f'{k:>11}' for k in METRICS))
    for x in summary:
        if x['round']==a.rounds: print(f"{x['method']:6} " + ' '.join(f'{x[k]:11.4f}' for k in METRICS))
    comparisons = []
    for m,b in [('KAN','EDGE'),('MLP','EDGE'),('KAN','MLP'),('KAN','Global'),('MLP','Global'),('EDGE','Global')]:
        print(f'\n{m} minus {b} (negative favours {m})')
        for k in METRICS:
            gap = ref_values(m,a.rounds,k)-ref_values(b,a.rounds,k)
            gap = gap[np.isfinite(gap)]; n = len(gap)
            mean = finite_mean(gap)
            half = float(t.ppf(.975,n-1)*gap.std(ddof=1)/np.sqrt(n)) if n>1 else np.nan
            better = int((gap<0).sum())
            print(f'  {k:11} {mean:8.4f}  95% interval +/- {half:.4f}  better on {better}/{n} valid references')
            comparisons.append(dict(method=m, baseline=b, metric=k, difference=mean, ci_low=mean-half, ci_high=mean+half, valid_refs=n, better_refs=better))
    write_csv(a.output/'paired_comparisons.csv', comparisons)
    if not a.no_plots:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        for k in METRICS:
            fig, ax = plt.subplots(figsize=(7,4))
            for m in METHODS:
                subset = [x for x in summary if x['method']==m]
                ax.plot([x['search_attempts'] for x in subset], [x[k] for x in subset], marker='o', label=m)
            ax.set(xlabel='Cumulative search attempts (excluding evaluation)', ylabel=k.replace('_',' '))
            ax.legend(); ax.grid(alpha=.2); fig.tight_layout()
            fig.savefig(a.output/f'{k}.png', dpi=160); plt.close(fig)
    print(f'\nSaved comparison to {a.output}')
    print('Predictive discrepancy is conditional on finite evaluation results; see eval_fail_rate in per_run_round.csv.')
    print('Error is Euclidean distance in log-parameter space; confidence intervals are paired reference-level t intervals, unadjusted for multiple comparisons.')


if __name__ == '__main__':
    main()
