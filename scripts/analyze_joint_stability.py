#!/usr/bin/env python3
"""Recompute joint qualification from the original package's saved dense-K errors.

The original data package is read only. Each of its four 1000-draw batches is
summarized separately; no new random draws or spectral reconstruction is run.
"""
from pathlib import Path
import argparse
import csv
import json
import hashlib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / 'results/machine/station_revision'

BATCHES = ['main', 'independent_1', 'independent_2', 'independent_3']
UNIT_MEAN = 'unit_sum_arithmetic_mean'
TOLERANCES = np.array([0.01, 0.10])
REQUIRED_COUNT = 950


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def recompute(data_root, output_dir):
    data_root = Path(data_root).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    frozen = data_root / 'results/machine/dense_k'
    require(output_dir != frozen and frozen not in output_dir.parents,
            'Output must not be inside the frozen dense-K input directory.')
    loaded, rows, sets, checks = {}, [], [], []
    for batch in BATCHES:
        path = data_root / 'results' / 'machine' / 'dense_k' / f'{batch}.npz'
        with np.load(path, allow_pickle=False) as archive:
            data = {key: archive[key].copy() for key in archive.files}
        errors, windows, signed = data['errors'], data['window_errors'], data['signed_distance']
        require(errors.shape == (1000, 4, 21, 5, 2), f'{batch}: unexpected error axes')
        require(np.array_equal(data['K'], np.arange(1, 22)), f'{batch}: unexpected K values')
        require(data['tasks'].tolist() == ['distance', 'both_surfaces'], f'{batch}: task order')
        require(data['windows'].tolist() == ['July', 'December'], f'{batch}: window order')
        require(len(np.unique(data['replicate_id'])) == 1000, f'{batch}: repeated draw IDs')
        require(np.isfinite(errors).all() and (errors >= 0).all(), f'{batch}: invalid errors')
        require(np.array_equal(errors[..., 0], np.abs(signed)), f'{batch}: distance definition mismatch')
        require(np.array_equal(errors[..., 1], windows.max(axis=-1)), f'{batch}: structure definition mismatch')
        require(np.all(errors[..., 0] <= windows.sum(axis=-1) + 2e-14), f'{batch}: triangle bound')
        if loaded:
            for key in ['K', 'operators', 'sites', 'tasks', 'windows']:
                require(np.array_equal(data[key], loaded['main'][key]), f'{batch}: {key} order differs')
        passing = errors <= TOLERANCES
        counts = np.all(passing, axis=-1).sum(axis=0)
        data['joint_counts'] = counts
        data['single_counts'] = passing.sum(axis=0)
        loaded[batch] = data
        checks.append(dict(batch=batch, input_file=f'results/machine/dense_k/{batch}.npz',
                           sha256=hashlib.sha256(path.read_bytes()).hexdigest(), errors_shape=list(errors.shape),
                           max_distance_definition_discrepancy=float(abs(errors[..., 0]-abs(signed)).max()),
                           max_surface_definition_discrepancy=float(abs(errors[..., 1]-windows.max(axis=-1)).max()),
                           triangle_bound_verified=True))
        for oi, operator in enumerate(data['operators'].tolist()):
            for si, site in enumerate(data['sites'].tolist()):
                qualified = data['K'][counts[oi, :, si] >= REQUIRED_COUNT].tolist()
                singles = [data['K'][data['single_counts'][oi, :, si, ti] >= REQUIRED_COUNT].tolist()
                           for ti in range(2)]
                intersection = sorted(set(singles[0]) & set(singles[1]))
                sets.append(dict(batch=batch, operator=operator, site=site,
                                 qualified_K=qualified,
                                 min_qualified_K=min(qualified) if qualified else None,
                                 min_joint_pass_count=int(counts[oi, qualified[0]-1, si]) if qualified else None,
                                 single_distance_qualified_K=singles[0],
                                 single_surface_qualified_K=singles[1],
                                 single_intersection_min_K=min(intersection) if intersection else None,
                                 joint_count_at_single_intersection_min=int(counts[oi, intersection[0]-1, si]) if intersection else None))
                for ki, k in enumerate(data['K'].tolist()):
                    distance = passing[:, oi, ki, si, 0]
                    structure = passing[:, oi, ki, si, 1]
                    n_joint = int((distance & structure).sum())
                    rows.append(dict(batch=batch, operator=operator, site=site, K=k, n=1000,
                                     both_pass_count=n_joint,
                                     distance_only_count=int((distance & ~structure).sum()),
                                     surface_only_count=int((~distance & structure).sum()),
                                     neither_count=int((~distance & ~structure).sum()),
                                     distance_pass_count=int(distance.sum()),
                                     surface_pass_count=int(structure.sum()),
                                     joint_pass_fraction=n_joint/1000,
                                     joint_qualifies=n_joint >= REQUIRED_COUNT))
    main = loaded['main']
    oi = main['operators'].tolist().index(UNIT_MEAN)
    qualification = np.stack([loaded[b]['joint_counts'] >= REQUIRED_COUNT for b in BATCHES])
    single_qualification = np.stack([loaded[b]['single_counts'] >= REQUIRED_COUNT for b in BATCHES])
    unanimous = np.all(qualification == qualification[0], axis=0)
    single_unanimous = np.all(single_qualification == single_qualification[0], axis=0)
    k10 = main['K'].tolist().index(10)
    medians = [dict(site=site,
                    distance_median=float(np.median(main['errors'][:, oi, k10, si, 0])),
                    surface_median=float(np.median(main['errors'][:, oi, k10, si, 1])),
                    July_median=float(np.median(main['window_errors'][:, oi, k10, si, 0])),
                    December_median=float(np.median(main['window_errors'][:, oi, k10, si, 1])))
               for si, site in enumerate(main['sites'].tolist())]
    unit_rows = [row for row in rows if row['operator'] == UNIT_MEAN]
    summary = dict(
        source='Saved complete-K paired errors; each batch evaluated separately',
        input_files=[f'results/machine/dense_k/{batch}.npz' for batch in BATCHES],
        tolerances=dict(distance=0.01, both_surfaces=0.10), required_count=REQUIRED_COUNT,
        draws_per_batch=1000, batches=BATCHES,
        sites=main['sites'].tolist(), operators=main['operators'].tolist(), K=main['K'].tolist(),
        error_axes=['draw', 'operator', 'K', 'site', 'task'],
        unit_mean_batch_site_sets=[record for record in sets if record['operator'] == UNIT_MEAN],
        all_target_batch_site_sets=sets,
        unit_mean_joint_counts=unit_rows,
        unit_mean_joint_agreement=dict(
            unanimous_decisions=int(unanimous[oi].sum()), total_decisions=int(unanimous[oi].size),
            fraction=float(unanimous[oi].mean()),
            identical_full_sets=int(np.all(unanimous[oi], axis=0).sum()), total_site_sets=5),
        all_target_joint_agreement=dict(
            unanimous_decisions=int(unanimous.sum()), total_decisions=int(unanimous.size),
            fraction=float(unanimous.mean()),
            identical_full_sets=int(np.all(unanimous, axis=1).sum()), total_operator_site_sets=20),
        all_target_single_agreement=dict(
            unanimous_decisions=int(single_unanimous.sum()), total_decisions=int(single_unanimous.size),
            fraction=float(single_unanimous.mean()),
            identical_full_sets=int(np.all(single_unanimous, axis=1).sum()), total_operator_site_task_sets=40),
        unit_mean_K10_medians=medians)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir/'unit_mean_joint_counts.csv', unit_rows)
    set_rows = [{key: (';'.join(map(str, value)) if isinstance(value, list) else value)
                 for key, value in record.items()} for record in sets]
    write_csv(output_dir/'station_joint_qualifying_sets.csv', set_rows)
    write_csv(output_dir/'unit_mean_K10_task_medians.csv', medians)
    (output_dir/'joint_stability_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(f'Written {len(unit_rows)} paired-count rows and {len(medians)} K=10 median rows.')
    print('Normalized-mean agreement: '
          f"{summary['unit_mean_joint_agreement']['unanimous_decisions']}/"
          f"{summary['unit_mean_joint_agreement']['total_decisions']} decisions; "
          f"{summary['unit_mean_joint_agreement']['identical_full_sets']}/5 complete sets.")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT,
                        help='Unpacked original soundscape data/code directory containing results/machine/dense_k.')
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT,
                        help='Summary output directory; the frozen input directory is protected.')
    args = parser.parse_args()
    recompute(args.data_root, args.output_dir)


if __name__ == '__main__':
    main()
