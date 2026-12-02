"""Dense K=1..21 reconstruction using four previously saved schedule batches.

Reconstruct the current dense-K outputs from saved spectra and schedules.
Each output batch remains separate; main is not pooled with validation batches.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

for thread_variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[thread_variable] = '1'
import numpy as np
from numba import njit

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT if (ROOT/'data/frozen_spectra.npz').is_file() else ROOT/'data_code/soundscape_data_code_zh'
sys.path.insert(0, str(BASE / 'scripts'))
from spectral_core import OPS, LEGACY_KS as OLD_KS, project, select, windows, rms
from _frozen_inputs import load_inputs

KS = np.arange(1, 22)
TASKS = ('distance', 'both_surfaces')
OUT = ROOT / 'results/machine/dense_k'
SOURCES = {
    'spectra': BASE / 'data/frozen_spectra.npz',
    'main_schedules': BASE / 'data/random_schedules_extended.npz',
    'independent_schedules': ROOT / 'results/machine/independent_schedule_stability.npz',
    'reference': BASE / 'outputs/fixed_reference/fixed_reference_surfaces.npz',
    'main_old_errors': BASE / 'outputs/fixed_reference/station_metrics.csv',
    'independent_old_errors': ROOT / 'results/machine/station_error_stability.npz',
}
_RAW = _UNIT = _REF = _SCHEDULES = _SITES = None


@njit(cache=False)
def prefix_centers(raw, unit, offsets):
    """Insertion-sort each prefix: exact coordinatewise median, cumulative mean."""
    centers = np.empty((4, 21, 5, 10, 48, 64), dtype=np.float64)
    for s in range(5):
        for d in range(10):
            for t in range(48):
                for f in range(64):
                    raw_sorted = np.empty(21, dtype=np.float64)
                    unit_sorted = np.empty(21, dtype=np.float64)
                    raw_sum = 0.0
                    unit_sum = 0.0
                    for j in range(21):
                        p = offsets[s, t, j]
                        rv = raw[s, d, t, p, f]
                        uv = unit[s, d, t, p, f]
                        raw_sum += rv
                        unit_sum += uv
                        ir = j
                        while ir > 0 and raw_sorted[ir-1] > rv:
                            raw_sorted[ir] = raw_sorted[ir-1]
                            ir -= 1
                        raw_sorted[ir] = rv
                        iu = j
                        while iu > 0 and unit_sorted[iu-1] > uv:
                            unit_sorted[iu] = unit_sorted[iu-1]
                            iu -= 1
                        unit_sorted[iu] = uv
                        k = j + 1
                        half = k // 2
                        if k % 2:
                            rm = raw_sorted[half]
                            um = unit_sorted[half]
                        else:
                            rm = (raw_sorted[half-1] + raw_sorted[half]) / 2.0
                            um = (unit_sorted[half-1] + unit_sorted[half]) / 2.0
                        centers[0, j, s, d, t, f] = rm
                        centers[1, j, s, d, t, f] = raw_sum / k
                        centers[2, j, s, d, t, f] = um
                        centers[3, j, s, d, t, f] = unit_sum / k
    return centers


def init_worker():
    global _RAW, _UNIT, _REF, _SCHEDULES, _SITES
    data = load_inputs()
    _RAW = data['psd']
    _UNIT = _RAW / _RAW.sum(axis=-1, keepdims=True)
    _SITES = data['sites']
    with np.load(SOURCES['reference']) as z:
        _REF = z['surfaces'].copy()
        np.testing.assert_array_equal(z['sites'], _SITES)
    with np.load(SOURCES['main_schedules']) as z:
        main = z['schedule_offsets'][..., :21].copy()
    with np.load(SOURCES['independent_schedules']) as z:
        independent = z['schedule_offsets'][..., :21].copy()
    _SCHEDULES = np.concatenate([main[None], independent], axis=0)
    assert _SCHEDULES.shape == (4, 1000, 5, 48, 21)
    assert np.take_along_axis(data['common_mask'][None, None], _SCHEDULES, axis=-1).all()


def compute(key):
    batch, rep = key
    centers = prefix_centers(_RAW, _UNIT, _SCHEDULES[batch, rep])
    errors = np.empty((4, 21, 5, 2))
    window_errors = np.empty((4, 21, 5, 2))
    signed_distance = np.empty((4, 21, 5))
    dref = rms(_REF[:, :, 0] - _REF[:, :, 1])
    for oi in range(4):
        for ki in range(21):
            surface = windows(project(np.log(centers[oi, ki])))
            e = rms(surface - _REF[oi])
            delta = rms(surface[:, 0] - surface[:, 1]) - dref[oi]
            assert np.all(abs(delta) <= e.sum(axis=1) + 2e-14)
            errors[oi, ki, :, 0] = abs(delta)
            errors[oi, ki, :, 1] = e.max(axis=1)
            window_errors[oi, ki] = e
            signed_distance[oi, ki] = delta
    return errors, window_errors, signed_distance


def numpy_reference(batch, rep):
    """Original implementation, used independently for numerical reconciliation."""
    errors = np.empty((4, 21, 5, 2))
    for oi, src in enumerate((_RAW, _RAW, _UNIT, _UNIT)):
        x = select(src, _SCHEDULES[batch, rep])
        dref = rms(_REF[oi, :, 0] - _REF[oi, :, 1])
        for ki, k in enumerate(KS):
            center = np.median(x[:, :, :, :k], axis=3) if oi % 2 == 0 else x[:, :, :, :k].mean(axis=3)
            m = windows(project(np.log(center)))
            errors[oi, ki, :, 0] = abs(rms(m[:, 0] - m[:, 1]) - dref)
            errors[oi, ki, :, 1] = rms(m - _REF[oi]).max(axis=1)
    return errors


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def provenance():
    return {
        'source_files': {str(p.relative_to(ROOT)): sha(p) for p in SOURCES.values()},
        'code_sha256': sha(Path(__file__)),
        'K': KS.tolist(), 'operators': list(OPS), 'tasks': list(TASKS),
        'errors_axes': ['replicate', 'operator', 'K', 'site', 'task'],
        'window_errors_axes': ['replicate', 'operator', 'K', 'site', 'window'],
        'signed_distance_axes': ['replicate', 'operator', 'K', 'site'],
        'batch_names': ['main', 'independent_1', 'independent_2', 'independent_3'],
        'unchanged_definitions': 'Fixed operator-specific all-candidate reference; raw or unit-sum aggregation; coordinatewise median or mean; daily CLR; window coordinatewise median followed by two projections; RMS distance absolute deviation; max of July/December RMS surface errors.',
        'optimization': 'Insertion-sorted prefixes for all medians; cumulative means; no fastmath; float64.',
        'scope': 'Saved schedules reused exactly; no new random arrangements; no PSD recomputation; batches not pooled.',
        'versions': {'numpy': np.__version__, 'python': sys.version},
    }


def benchmark():
    OUT.mkdir(parents=True, exist_ok=True)
    init_worker()
    first_start = time.perf_counter()
    got = compute((0, 0))[0]
    first_seconds = time.perf_counter() - first_start
    start = time.perf_counter()
    direct = numpy_reference(0, 0)
    direct_seconds = time.perf_counter() - start
    np.testing.assert_allclose(got, direct, atol=2e-14, rtol=0)
    times = []
    for rep in (1, 2, 3):
        start = time.perf_counter()
        v = compute((0, rep))[0]
        times.append(time.perf_counter() - start)
        assert np.isfinite(v).all()
    old = old_errors(0)
    np.testing.assert_allclose(got[:, np.array(OLD_KS)-1], old[0], atol=2e-14, rtol=0)
    ind = compute((1, 0))[0]
    np.testing.assert_allclose(ind[:, np.array(OLD_KS)-1], old_errors(1)[0], atol=2e-14, rtol=0)
    result = {'jit_including_seconds': first_seconds, 'numpy_direct_seconds': direct_seconds,
              'warm_seconds': times, 'warm_mean_seconds': float(np.mean(times)),
              'numpy_max_absolute_discrepancy': float(abs(got-direct).max()),
              'tolerance': 2e-14, 'status': 'PASS', 'provenance': provenance()}
    print(json.dumps(result, ensure_ascii=False), flush=True)


def old_errors(batch):
    if batch:
        with np.load(SOURCES['independent_old_errors']) as z:
            return z['errors'][batch-1].copy()
    import pandas as pd
    frame = pd.read_csv(SOURCES['main_old_errors'], float_precision='round_trip')
    index = pd.MultiIndex.from_product([range(1,1001), OPS, OLD_KS, _SITES], names=['replicate_id','operator','K','site'])
    f = frame.set_index(['replicate_id','operator','K','site']).loc[index]
    return np.stack([f.D_absolute_deviation.to_numpy(), f[['E_July','E_December']].max(axis=1).to_numpy()], axis=-1).reshape(1000,4,7,5,2)


def run(batches, workers, force=False):
    OUT.mkdir(parents=True, exist_ok=True)
    init_worker()
    prov = provenance()
    names = prov['batch_names']
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker) as pool:
        for batch in batches:
            dest = OUT / f'{names[batch]}.npz'
            if dest.exists() and not force:
                print(f'{dest.name}: already complete; skipped', flush=True)
                continue
            progress = OUT / f'{names[batch]}_checkpoint.npz'
            errors = np.full((1000,4,21,5,2), np.nan)
            window_errors = np.full_like(errors, np.nan)
            signed_distance = np.full((1000,4,21,5), np.nan)
            completed = 0
            if progress.exists() and not force:
                with np.load(progress) as z:
                    completed = int(z['completed'])
                    errors[:] = z['errors']
                    window_errors[:] = z['window_errors']
                    signed_distance[:] = z['signed_distance']
            start = time.perf_counter()
            for i, values in enumerate(pool.map(compute, [(batch,r) for r in range(completed,1000)], chunksize=2), completed):
                errors[i], window_errors[i], signed_distance[i] = values
                if (i+1) % 100 == 0:
                    np.savez_compressed(progress, errors=errors, window_errors=window_errors,
                                        signed_distance=signed_distance, completed=i+1)
                    print(f'{names[batch]} {i+1}/1000; elapsed {time.perf_counter()-start:.1f}s', flush=True)
            assert np.isfinite(errors).all() and (errors >= 0).all()
            old = old_errors(batch)
            gap = abs(errors[:,:,np.array(OLD_KS)-1] - old)
            np.testing.assert_allclose(errors[:,:,np.array(OLD_KS)-1], old, atol=2e-14, rtol=0)
            old_decisions = old <= np.array([.01,.10])
            new_decisions = errors[:,:,np.array(OLD_KS)-1] <= np.array([.01,.10])
            np.testing.assert_array_equal(new_decisions, old_decisions)
            np.savez_compressed(dest, errors=errors, window_errors=window_errors,
                                signed_distance=signed_distance, K=KS, operators=OPS,
                                sites=_SITES, tasks=TASKS, windows=['July','December'],
                                replicate_id=np.arange(1,1001), batch=names[batch])
            report = {'status':'PASS','batch':names[batch],'seconds':time.perf_counter()-start,
                      'resume_from':completed,'workers':workers,'old_seven_K_max_discrepancy':float(gap.max()),
                      'old_seven_K_comparisons':int(gap.size), 'old_acceptance_decisions_unchanged':True,
                      'result_sha256':sha(dest),'source_files':prov['source_files']}
            # Keep the final checkpoint as a recoverable intermediate; it is clearly named.
            print(json.dumps(report,ensure_ascii=False),flush=True)
    for p in SOURCES.values():
        assert sha(p) == prov['source_files'][str(p.relative_to(ROOT))], str(p)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', action='store_true')
    parser.add_argument('--force', action='store_true', help='Recompute even if saved dense outputs exist')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--batches', nargs='+', type=int, default=[0,1,2,3], choices=range(4))
    args = parser.parse_args()
    if args.benchmark:
        benchmark()
    else:
        assert 1 <= args.workers <= 6
        run(args.batches, args.workers, args.force)
