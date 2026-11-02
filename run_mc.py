"""Parallel Quickscan Monte Carlo (Linux server, 50 CPU workers by default).

The baseline EXIOBASE model is loaded ONCE in the parent, then inherited by
forked workers via copy-on-write. Only use on Linux/Unix with 'fork'. Inference
is identical to serial run_mc.py: the random draws are generated serially in
precisely the old scenario/run order, regardless of worker scheduling.

Results:
  results_quickscan_mc.csv                 (all runs, all extensions)
  results_quickscan_resources.csv          (per intervention / 1,000-run blocks)

Resource caveat: sums of per-worker RSS double-count shared EXIOBASE memory.
We report worker USS (unique private memory) and PSS where the OS supports it.
CPU time is accumulated per task. Peak worker RSS/USS are sampled at task end.

Run:
  python run_mc.py
  QUICKSCAN_WORKERS=50 python run_mc.py

Dependencies: pymrio, pandas, numpy, psutil; threadpoolctl recommended.
"""
from __future__ import annotations

# Limit nested BLAS parallelism BEFORE importing numpy/pymrio. Each worker
# is a full process; threads inside every process cause oversubscription.
import os
for _key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'

import csv
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import psutil

from run_example import load_model

N = 50000
RNG_SEED = 1234
PROGRESS_EVERY = 1000
CHUNK_SIZE = 200                 # exactly 5 chunks per checkpoint
WORKERS = int(os.environ.get('QUICKSCAN_WORKERS', '50'))
SCENARIOS = ('diet', 'transport', 'beef', 'combined')
OUT = 'results_quickscan_mc.csv'
RESOURCES_OUT = 'results_quickscan_resources.csv'

# Initialized in the parent *before* forking. Workers inherit via COW.
_SHARED_MODEL = None
_FIELDS = ['intervention', 'run_id', 'extension', 'penetration', 'rebound_share',
           'transport_Ry', 'beef_Rs', 'baseline', 'after_no_rebound',
           'after_rebound', 'reduction_pct_no_rebound', 'reduction_pct_rebound']


def draw_params(rng, scenario):
    # IDENTICAL sampling definitions and draw order to the serial script.
    if scenario == 'diet':
        return dict(penetration=rng.uniform(.20, .60), rebound_share=rng.uniform(.10, .90))
    if scenario == 'transport':
        return dict(transport_Ry=rng.uniform(.70, .90), rebound_share=rng.uniform(.10, .90))
    if scenario == 'beef':
        return dict(beef_Rs=rng.uniform(.50, .75))
    if scenario == 'combined':
        return dict(penetration=rng.uniform(.25, .70), rebound_share=rng.uniform(.10, .90),
                    transport_Ry=rng.uniform(.70, .90), beef_Rs=rng.uniform(.50, .75))
    raise ValueError(scenario)


def _mem(proc):
    rss = proc.memory_info().rss / 2**20
    try:
        full = proc.memory_full_info()
        uss = full.uss / 2**20
        pss = full.pss / 2**20 if hasattr(full, 'pss') else float('nan')
    except (psutil.Error, AttributeError, PermissionError):
        uss, pss = float('nan'), float('nan')
    return rss, uss, pss


def _worker(task):
    """One chunk: no shared data mutation, deterministic row order."""
    scenario, start_id, params_chunk = task
    if _SHARED_MODEL is None:
        raise RuntimeError('Shared model unavailable: Linux fork is required.')
    # Prevent nested BLAS threads even if the parent initialized an existing pool.
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=1)
    except ImportError:
        pass
    proc = psutil.Process(os.getpid())
    cpu0 = proc.cpu_times()
    t0 = time.perf_counter()
    rows = []
    for run_id, params in enumerate(params_chunk, start_id):
        baseline, no, rb = _SHARED_MODEL.evaluate(scenario, **params)
        for extension, b in baseline.items():
            rows.append(dict(intervention=scenario, run_id=run_id, extension=extension,
                             **params, baseline=b, after_no_rebound=no[extension],
                             after_rebound=rb[extension],
                             reduction_pct_no_rebound=100*(1-no[extension]/b),
                             reduction_pct_rebound=100*(1-rb[extension]/b)))
    cpu1 = proc.cpu_times()
    rss, uss, pss = _mem(proc)
    usage = dict(pid=os.getpid(), runs=len(params_chunk),
                 cpu_user_seconds=cpu1.user-cpu0.user,
                 cpu_system_seconds=cpu1.system-cpu0.system,
                 worker_wall_seconds=time.perf_counter()-t0,
                 worker_rss_mb=rss, worker_uss_mb=uss, worker_pss_mb=pss)
    return rows, usage


def _tasks_for_scenario(rng, scenario):
    """Generate all draws in serial order; RNG independent of scheduling."""
    params = [draw_params(rng, scenario) for _ in range(N)]
    return [(scenario, i+1, params[i:i+CHUNK_SIZE]) for i in range(0, N, CHUNK_SIZE)]


def _resource_row(scenario, checkpoint, completed, started, previous, usage_block,
                  usage_total, worker_stats, parent, total_start):
    now = time.perf_counter()
    elapsed = now-started
    block_elapsed = now-previous
    cpu_block = sum(u['cpu_user_seconds']+u['cpu_system_seconds'] for u in usage_block)
    cpu_total = sum(u['cpu_user_seconds']+u['cpu_system_seconds'] for u in usage_total)
    user_cpu = sum(u['cpu_user_seconds'] for u in usage_total)
    system_cpu = sum(u['cpu_system_seconds'] for u in usage_total)
    prss, puss, ppss = _mem(parent)
    # Values at the end of the last task processed by each worker.
    wrss = sum(u['worker_rss_mb'] for u in worker_stats.values())
    wuss = sum(u['worker_uss_mb'] for u in worker_stats.values())
    wpss = sum(u['worker_pss_mb'] for u in worker_stats.values())
    return dict(intervention=scenario, checkpoint=checkpoint, completed_runs=completed,
                workers_requested=WORKERS, workers_seen=len(worker_stats),
                scenario_wall_seconds=elapsed,
                last_block_wall_seconds=block_elapsed,
                total_wall_seconds=now-total_start,
                scenario_user_cpu_seconds=user_cpu,
                scenario_system_cpu_seconds=system_cpu,
                scenario_total_cpu_seconds=cpu_total,
                last_block_cpu_seconds=cpu_block,
                scenario_average_cpu_percent=100*cpu_total/elapsed if elapsed else 0,
                last_block_average_cpu_percent=100*cpu_block/block_elapsed if block_elapsed else 0,
                parent_rss_mb=prss, parent_uss_mb=puss, parent_pss_mb=ppss,
                sampled_worker_sum_rss_mb=wrss,
                sampled_worker_sum_uss_mb=wuss,
                sampled_worker_sum_pss_mb=wpss,
                sampled_parent_plus_workers_uss_mb=puss+wuss,
                logical_cpu_count=os.cpu_count())


def main():
    global _SHARED_MODEL
    if 'fork' not in mp.get_all_start_methods():
        raise RuntimeError('This version requires Linux/Unix fork to share the large EXIOBASE model. '
                           'Run it on the manuscript server, not native Windows.')
    if WORKERS < 1 or N % PROGRESS_EVERY or PROGRESS_EVERY % CHUNK_SIZE:
        raise ValueError('Workers must be positive, and chunk size must divide checkpoint and N.')

    total_start = time.perf_counter()
    _SHARED_MODEL = load_model()  # ONCE, ahead of forking
    load_secs = time.perf_counter()-total_start
    print(f'Baseline loaded once in {load_secs:.1f}s; n={_SHARED_MODEL.n}; '
          f'hospitality columns={len(_SHARED_MODEL.J)}; workers={WORKERS}; '
          f'iterations={N} per scenario', flush=True)
    rng = np.random.default_rng(RNG_SEED)
    parent = psutil.Process(os.getpid())
    resource_rows = []
    # The context is explicitly fork, so workers inherit _SHARED_MODEL.
    ctx = mp.get_context('fork')
    with ProcessPoolExecutor(max_workers=WORKERS, mp_context=ctx) as executor, \
         open(OUT, 'w', newline='', encoding='utf-8') as fp:
        writer = csv.DictWriter(fp, fieldnames=_FIELDS)
        writer.writeheader()
        for scenario in SCENARIOS:
            tasks = _tasks_for_scenario(rng, scenario)
            start = time.perf_counter()
            previous = start
            worker_stats = {}
            usage_total, usage_block = [], []
            completed = 0
            # executor.map preserves task order even if completion order differs.
            for rows, usage in executor.map(_worker, tasks, chunksize=1):
                writer.writerows(rows)
                completed += usage['runs']
                usage_total.append(usage)
                usage_block.append(usage)
                worker_stats[usage['pid']] = usage
                if completed % PROGRESS_EVERY == 0 or completed == N:
                    r = _resource_row(scenario, 'checkpoint', completed, start, previous,
                                      usage_block, usage_total, worker_stats, parent, total_start)
                    resource_rows.append(r)
                    print(f'{scenario}: {completed:,}/{N:,} | '
                          f'last 1k {r["last_block_wall_seconds"]:.2f}s wall, '
                          f'{r["last_block_cpu_seconds"]:.2f}s worker CPU | '
                          f'total {r["scenario_wall_seconds"]:.2f}s wall, '
                          f'{r["scenario_total_cpu_seconds"]:.2f}s worker CPU | '
                          f'workers seen {r["workers_seen"]} | '
                          f'workers unique RAM ~{r["sampled_worker_sum_uss_mb"]:.0f} MB',
                          flush=True)
                    previous = time.perf_counter()
                    usage_block = []
                    fp.flush()
                    pd.DataFrame(resource_rows).to_csv(RESOURCES_OUT, index=False)
            r = _resource_row(scenario, 'scenario_total', completed, start, start,
                              usage_total, usage_total, worker_stats, parent, total_start)
            resource_rows.append(r)
            pd.DataFrame(resource_rows).to_csv(RESOURCES_OUT, index=False)

    

if __name__ == '__main__':
    main()
