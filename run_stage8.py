"""Stage 8. Put beside the supplied run_stage7.py and run with system Python.
Uses the Stage 7 code and existing EDGE variant without editing previous files.
The three physical systems are fixed test cases, not independent population samples.
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import run_stage7 as st
import numpy as np

ROOT = Path(__file__).resolve().parent
SCALE = ROOT / 'results/my-full-run/scaler.npz'
RATES = [[.007, .40, .80, .008], [.014, .65, 1.15, .013], [.008, .55, 1.10, .014]]
BOXES = {
    'inside': ([-5.5, -3., -5., -5.], [-.5, .5, 2., 2.]),
    'mild': ([-4., -4.6, -5., -5.], [1., -1.1, 2., 2.]),
    'original': ([-3., -5., -5., -5.], [2., -1.5, 2., 2.]),
}
METHODS = tuple(st.METHODS) + ('MLP-Gaussian',)
original_proposal = st.learned_proposal


def proposal(z, d, method, key):
    if method != 'MLP-Gaussian':
        return original_proposal(z, d, method, key)
    seed = int(st.rng(key, 4).integers(2**31))
    start = time.perf_counter()
    model = st.fit_surrogate(z, d, method, seed)
    elapsed = time.perf_counter() - start
    candidates = st.rng(key, 5).uniform(st.GLO, st.GHI, size=(st.POOL_SIZE, 4))
    elite = candidates[np.argsort(st.predict(model, candidates))[:st.TOP_K]]
    focused = st.gaussian_samples(elite, st.rng(key, 6))
    global_draws = st.rng(key, 7).uniform(st.GLO, st.GHI, size=(st.N_GLOBAL, 4))
    return np.vstack([focused, global_draws]), dict(
        beta=np.nan, candidate_ess=np.nan, training_seconds=elapsed)


def worker(job):
    case, box, payload = job
    # Each spawned worker executes one job at a time. Reset every case-specific
    # value on entry. GT is used only in metrics and reference generation.
    st.GT = np.log(RATES[case])
    st.ILO, st.IHI = map(np.array, BOXES[box])
    st.METHODS = METHODS
    st.learned_proposal = proposal
    return f"case={case+1} box={box} " + st.run_job(payload)


def validate():
    assert st.N == 125 and st.TOP_K == st.TARGET_ESS == 200
    for name, (lo, hi) in BOXES.items():
        lo, hi = np.array(lo), np.array(hi)
        assert np.all(lo >= st.GLO) and np.all(hi <= st.GHI)
        assert np.allclose(hi-lo, [5, 3.5, 7, 7])
        for rates in RATES:
            truth = np.log(rates)
            outside = (truth < lo) | (truth > hi)
            assert np.array_equal(outside, [name != 'inside']*2 + [False]*2)


METRICS = ('predictive', 'predictive_failure', 'parameter_error',
           'best', 'top10', 'search_failure', 'duplicate_rate', 'runtime_seconds')


def summarize(out, jobs):
    rows = []
    for case, box, (folder, r, s, _, _, rounds, _) in jobs:
        for m in METHODS:
            path = folder / f'ref{r}-seed{s}' / m / 'final.json'
            row = json.loads(path.read_text())
            assert (row['reference'], row['seed'], row['method']) == (r, s, m)
            assert row['attempts'] == 125 * rounds and row['predictive_attempts'] == 50
            rows.append(dict(case=case+1, box=box, reference=r, seed=s, method=m,
                             **{k: row[k] for k in METRICS},
                             edge_boundary_rate=row['edge_boundary_rate'],
                             edge_final_ess=row['edge_final_ess']))
    st.write_csv(out/'runs.csv', rows)
    # Complete balanced design. Propagate an undefined predictive mean instead
    # of dropping a seed that had zero valid predictive simulations.
    def aggregate(keys):
        groups = {}
        for row in rows:
            key = tuple(row[k] for k in keys)
            groups.setdefault(key, []).append(row)
        return [dict(**dict(zip(keys, key)),
                     **{k:float(np.mean([v[k] for v in values])) for k in METRICS})
                for key, values in groups.items()]
    cells = aggregate(('case','box','method'))
    st.write_csv(out/'by_case_and_box.csv', cells)
    st.write_csv(out/'by_box.csv', aggregate(('box','method')))
    means = aggregate(('method',))
    st.write_csv(out/'summary.csv', means)
    pairs = [('KAN-Gaussian','MLP-Gaussian'),('KAN-Weighted1','MLP-Weighted1'),
             ('KAN-Gaussian','KAN-Weighted1'),('KAN-Gaussian','Global'),
             ('KAN-Gaussian','EDGE-Corrected'),('KAN-Weighted1','EDGE-Corrected')]
    c = {(v['case'],v['box'],v['method']):v for v in cells}
    diffs = []
    for case, box in sorted({(v['case'],v['box']) for v in cells}):
        for a,b in pairs:
            diffs.append(dict(case=case, box=box, first=a, second=b,
                              **{k:c[case,box,a][k]-c[case,box,b][k] for k in METRICS}))
    st.write_csv(out/'paired_by_case_and_box.csv',diffs)
    print('Method                Predictive   PredFail   LogError  SearchFail')
    for v in means:
        print(f"{v['method']:21} {v['predictive']:10.4f} {v['predictive_failure']:10.2%} "
              f"{v['parameter_error']:10.4f} {v['search_failure']:10.2%}")
    print('Primary comparison: KAN-Gaussian minus MLP-Gaussian (negative favors KAN)')
    for v in diffs:
        if (v['first'],v['second']) == pairs[0]:
            print(f"case {v['case']} {v['box']:9} {v['predictive']:+.4f}")
    print('Results:',out)


def experiment(smoke, workers):
    nr, ns, rounds, nc = (1,1,3,1) if smoke else (3,2,5,len(RATES))
    boxes = ['original'] if smoke else list(BOXES)
    out = ROOT/'results'/('stage8-smoke' if smoke else 'stage8-generalization')
    out.mkdir(parents=True, exist_ok=True)
    master = 8120800 if smoke else 8120900
    files = [Path(__file__).resolve(), Path(st.__file__).resolve(), SCALE]
    files.extend(ROOT/name for name in ['run_edge_corrected.py','run_joint_recovery.py',
                 'mdnn.py','joint_sampling.py','lotka_volterra.py','lv_dataset.py'])
    manifest = dict(master=master, rates=RATES[:nc], boxes=BOXES, methods=METHODS,
                    keys=boxes, references_per_case=nr, seeds=ns, rounds=rounds,
                    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in files if p.exists()})
    config = out/'config.json'
    if config.exists():
        if json.loads(config.read_text()) != json.loads(json.dumps(manifest)):
            raise RuntimeError(f'Changed code or settings. Rename {out} before a new run.')
    else:
        st.write_json(config,manifest)
    scale = st.ds.load(SCALE)['scale']
    jobs = []
    for case in range(nc):
        base = out/f'case-{case+1}'
        base.mkdir(exist_ok=True)
        st.GT = np.log(RATES[case])
        case_master = master + case
        refs = st.generate_references(base,nr,scale,case_master)
        for box in boxes:
            folder = base/box
            folder.mkdir(exist_ok=True)
            for r,ref in enumerate(refs):
                for s in range(ns):
                    jobs.append((case,box,(folder,r,s,ref,scale,rounds,case_master)))
    print('Running',len(jobs),'paired groups of',len(METHODS),'methods',flush=True)
    with ProcessPoolExecutor(max_workers=min(workers,len(jobs)),
                             mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(worker,j) for j in jobs]
        for i,f in enumerate(as_completed(futures),1):
            print(f'[{i}/{len(jobs)}]',f.result(),flush=True)
    summarize(out,jobs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=7)
    parser.add_argument('--smoke', action='store_true',help='Only run the small test')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('Use at least one worker')
    validate()
    start = time.perf_counter()
    experiment(True,1)
    if not args.smoke:
        experiment(False,args.workers)
    print(f'Elapsed {(time.perf_counter()-start)/60:.1f} min')
