#!/usr/bin/env python3
"""Reaggregate saved reconstruction errors for each site.

Reads four saved batches separately. It never recomputes PSD, redraws schedules,
changes the target-specific reference, or pools stations/batches as replicates.
Acceptance is the exact inclusive comparison on the original float64 values;
small arithmetic audit tolerances are never used for acceptance decisions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/machine/sampling_decision"
OUTPUT = ROOT / "results/machine/station_revision"
OPS = ("coordinatewise_median", "coordinatewise_arithmetic_mean",
       "unit_sum_coordinatewise_median", "unit_sum_arithmetic_mean")
OP_LABEL = dict(zip(OPS, ("Original-scale median", "Original-scale mean", "Normalized median", "Normalized mean")))
SITES = ("4-3", "5-1", "6-5", "6-8", "7-3")
KS = tuple(range(1, 22))
LEGACY_KS = (1, 2, 3, 5, 10, 15, 21)
DENSE = ROOT / "results/machine/dense_k"
BATCHES = ("main_saved_1000", "independent_1", "independent_2", "independent_3")
TASKS = {"distance": ("D_absolute_deviation", .01), "both_surfaces": ("E_both_surfaces", .10)}
TOLS = (.01, .025, .05, .10, .20)
N = 1000
REQUIRED = 950
AUDIT_ATOL = 2e-14
KEYS = ["ensemble_id", "operator", "task", "site", "K"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    compression = {"method": "gzip", "mtime": 0} if path.name.endswith(".gz") else None
    frame.to_csv(path, index=False, float_format="%.17g", encoding="utf-8-sig",
                 lineterminator="\n", compression=compression)


def packed_ks(values) -> str:
    return ";".join(str(int(k)) for k in values)


def error_stats(values: np.ndarray) -> dict:
    q = np.quantile(values, [.025, .25, .5, .75, .975], method="linear")
    return dict(error_mean=float(values.mean()), error_min=float(values.min()),
                error_p025=float(q[0]), error_q25=float(q[1]), error_median=float(q[2]),
                error_q75=float(q[3]), error_p975=float(q[4]), error_max=float(values.max()),
                tolerance_threshold_950=float(np.sort(values)[REQUIRED - 1]))


def load_dense_frame(batch: str) -> pd.DataFrame:
    """Read saved dense errors; legacy CSV supplies the unchanged reference only."""
    legacy = pd.read_csv(SOURCE / f"station_metrics_{batch}.csv.gz", float_precision="round_trip")
    ref = legacy.groupby(["operator", "site"]).D_reference.first()
    name = "main" if batch == BATCHES[0] else batch
    with np.load(DENSE / f"{name}.npz", allow_pickle=False) as z:
        assert tuple(z["K"]) == KS and tuple(z["operators"]) == OPS and tuple(z["sites"]) == SITES
        assert tuple(z["tasks"]) == tuple(TASKS) and tuple(z["windows"]) == ("July", "December")
        np.testing.assert_array_equal(z["replicate_id"], np.arange(1, N + 1))
        assert z["errors"].shape == (N, 4, 21, 5, 2)
        index = pd.MultiIndex.from_product([range(1, N+1), OPS, KS, SITES],
                                          names=["arrangement_id", "operator", "K", "site"])
        frame = index.to_frame(index=False)
        frame["ensemble_id"] = batch
        frame["E_July"] = z["window_errors"][..., 0].ravel()
        frame["E_December"] = z["window_errors"][..., 1].ravel()
        frame["D_signed_deviation"] = z["signed_distance"].ravel()
        frame["D_absolute_deviation"] = z["errors"][..., 0].ravel()
        frame["E_both_surfaces"] = z["errors"][..., 1].ravel()
    frame["D_reference"] = ref.reindex(pd.MultiIndex.from_frame(frame[["operator", "site"]])).to_numpy()
    frame["D_sparse"] = frame.D_reference + frame.D_signed_deviation
    columns = ["E_July", "E_December", "D_signed_deviation", "D_absolute_deviation", "E_both_surfaces"]
    key = ["arrangement_id", "operator", "K", "site"]
    a = frame[frame.K.isin(LEGACY_KS)].set_index(key).sort_index()
    b = legacy.set_index(key).sort_index()
    assert a.index.equals(b.index)
    # The later CSV export/reconstruction differs from the original saved batch
    # by roundoff (~1e-16). This tolerance is only for reconciliation, never acceptance.
    np.testing.assert_allclose(a[columns].to_numpy(), b[columns].to_numpy(), rtol=0, atol=AUDIT_ATOL)
    for column, tol in TASKS.values():
        np.testing.assert_array_equal(a[column].to_numpy() <= tol, b[column].to_numpy() <= tol)
    return frame


def run(output: Path = OUTPUT, include_sweep: bool = True) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    checks = []

    def check(name, ok, count, detail=None):
        entry = dict(check=name, status="PASS" if bool(ok) else "FAIL", n_evaluated=int(count))
        if detail is not None:
            entry["detail"] = detail
        checks.append(entry)
        if not ok:
            raise AssertionError(f"{name}: {detail}")

    def close(name, a, b):
        residual = float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
        check(name, residual <= AUDIT_ATOL, np.size(a), dict(max_abs_residual=residual, audit_atol=AUDIT_ATOL))

    frames, manifest, summaries, windows, tolerance_rows, paired = {}, [], [], [], [], []
    reference = None
    expected = pd.MultiIndex.from_product([range(1, N + 1), OPS, KS, SITES],
                                          names=["arrangement_id", "operator", "K", "site"])
    for batch in BATCHES:
        source = SOURCE / f"station_metrics_{batch}.csv.gz"
        f = load_dense_frame(batch)
        dense_source = DENSE / ("main.npz" if batch == BATCHES[0] else f"{batch}.npz")
        manifest.append(dict(file=str(dense_source.relative_to(ROOT)), sha256=sha256(dense_source),
                             purpose="K=1..21 full-precision saved errors; legacy numerical overlap and exact decisions checked"))
        manifest.append(dict(file=str(source.relative_to(ROOT)), legacy_rows=140000, bytes=source.stat().st_size,
                             sha256=sha256(source), columns=list(f.columns)))
        check(f"{batch}: complete unique 1000 x 4 x 21 x 5 key grid", len(f) == 420000 and
              set(f.ensemble_id) == {batch} and
              pd.MultiIndex.from_frame(f[expected.names]).sort_values().equals(expected.sort_values()), len(f))
        number_cols = ["E_July", "E_December", "D_sparse", "D_reference", "D_signed_deviation",
                       "D_absolute_deviation", "E_both_surfaces"]
        check(f"{batch}: finite numeric values", np.isfinite(f[number_cols]).all().all(), len(f) * len(number_cols))
        nonnegative_cols = [c for c in number_cols if c != "D_signed_deviation"]
        check(f"{batch}: nonnegative errors and distances", (f[nonnegative_cols] >= 0).all().all(), len(f) * len(nonnegative_cols))
        close(f"{batch}: distance signed identity", f.D_signed_deviation, f.D_sparse - f.D_reference)
        close(f"{batch}: distance absolute identity", f.D_absolute_deviation, f.D_signed_deviation.abs())
        close(f"{batch}: surface maximum within station", f.E_both_surfaces, f[["E_July", "E_December"]].max(axis=1))
        check(f"{batch}: triangle bound", (f.D_absolute_deviation <= f.E_July + f.E_December + AUDIT_ATOL).all(), len(f))
        rg = f.groupby(["operator", "site"]).D_reference
        check(f"{batch}: reference fixed across arrangements and K", (rg.nunique() == 1).all(), 20)
        current_reference = rg.first().sort_index()
        if reference is None:
            reference = current_reference
        else:
            close(f"{batch}: shared target-specific reference", current_reference, reference)
        pivot = f.pivot(index=["arrangement_id", "K", "site"], columns="operator", values="D_sparse")
        for op in OPS[1:]:
            close(f"{batch}: K1 common sparse distance {op}", pivot.xs(1, level="K")[op], pivot.xs(1, level="K")[OPS[0]])
        for a, b in ((OPS[0], OPS[1]), (OPS[2], OPS[3])):
            close(f"{batch}: K2 paired sparse distance {a}", pivot.xs(2, level="K")[a], pivot.xs(2, level="K")[b])
        frames[batch] = f
        for (op, site, k), group in f.groupby(["operator", "site", "K"], sort=False):
            base = dict(ensemble_id=batch, operator=op, operator_label=OP_LABEL[op], site=site, K=int(k), n=N)
            for task, (column, tol) in TASKS.items():
                e = group[column].to_numpy()
                values = error_stats(e)
                count = int((e <= tol).sum())
                summaries.append(dict(**base, task=task, tolerance=tol, required_count=REQUIRED,
                                      pass_count=count, pass_fraction=count / N, qualifies=count >= REQUIRED, **values))
                threshold = values["tolerance_threshold_950"]
                check(f"{batch}/{op}/{site}/{k}/{task}: exact order-statistic boundary",
                      (e <= threshold).sum() >= REQUIRED and (e < threshold).sum() < REQUIRED and
                      (count >= REQUIRED) == (tol >= threshold), N)
                for t in TOLS:
                    c = int((e <= t).sum())
                    tolerance_rows.append(dict(**base, task=task, tolerance=t, required_count=REQUIRED,
                                               pass_count=c, pass_fraction=c / N, qualifies=c >= REQUIRED))
            for window in ("E_July", "E_December"):
                windows.append(dict(**base, window=window, **error_stats(group[window].to_numpy())))
            d = group.D_absolute_deviation.to_numpy() <= TASKS["distance"][1]
            s = group.E_both_surfaces.to_numpy() <= TASKS["both_surfaces"][1]
            counts = dict(both=int((d & s).sum()), distance_only=int((d & ~s).sum()),
                          surface_only=int((~d & s).sum()), neither=int((~d & ~s).sum()))
            check(f"{batch}/{op}/{site}/{k}: paired four-state partition", sum(counts.values()) == N, N)
            paired.append(dict(**base, distance_tolerance=.01, surface_tolerance=.10,
                               distance_pass_count=int(d.sum()), surface_pass_count=int(s.sum()), **counts))

    summary = pd.DataFrame(summaries)
    tolerance = pd.DataFrame(tolerance_rows)
    sets = []
    for key, group in tolerance.groupby(["ensemble_id", "operator", "operator_label", "task", "site", "tolerance"], sort=False):
        g = group.sort_values("K")
        accepted = g.loc[g.qualifies, "K"].tolist()
        sets.append(dict(zip(["ensemble_id", "operator", "operator_label", "task", "site", "tolerance"], key)) |
                    dict(n=N, required_count=REQUIRED, qualified_K=packed_ks(accepted), minimum_K=min(accepted) if accepted else "",
                         feasible=bool(accepted), **{f"K_{r.K}_pass_count": int(r.pass_count) for r in g.itertuples()}))
    sets = pd.DataFrame(sets)
    default_sets = sets[sets.apply(lambda row: row.tolerance == TASKS[row.task][1], axis=1)].copy()
    paired = pd.DataFrame(paired)

    # Previously saved site summaries provide a second reconstruction check.
    legacy = pd.read_csv(SOURCE / "illustrative_grid.csv", float_precision="round_trip")
    legacy = legacy[(legacy.scope == "site") & legacy.ensemble_id.isin(BATCHES)]
    index = KEYS + ["tolerance"]
    left = tolerance[tolerance.K.isin(LEGACY_KS)].set_index(index).sort_index()
    right = legacy.set_index(index).sort_index()
    check("all four batches: legacy site count keys", left.index.equals(right.index), len(left))
    check("all four batches: exact legacy site pass counts", (left.pass_count == right.pass_count).all(), len(left))
    check("all four batches: exact legacy site qualification flags", (left.qualifies == right.qualifies).all(), len(left))
    old_thresholds = pd.read_csv(SOURCE / "all_tolerance_thresholds.csv", float_precision="round_trip")
    old_thresholds = old_thresholds[(old_thresholds.scope == "site") & old_thresholds.ensemble_id.isin(BATCHES)]
    a = summary[summary.K.isin(LEGACY_KS)].set_index(KEYS).sort_index()
    b = old_thresholds.set_index(KEYS).sort_index()
    check("all four batches: legacy threshold keys", a.index.equals(b.index), len(a))
    close("all four batches: legacy 950th order statistics", a.tolerance_threshold_950, b.tolerance_threshold)

    # Stability: retain each batch count and set; do not create a pooled 4000-trial rate.
    stability_rows = []
    for key, group in summary.groupby(["operator", "operator_label", "task", "site", "K", "tolerance"], sort=False):
        g = group.set_index("ensemble_id")
        stability_rows.append(dict(zip(["operator", "operator_label", "task", "site", "K", "tolerance"], key)) |
            {f"{batch}_pass_count": int(g.loc[batch, "pass_count"]) for batch in BATCHES} |
            dict(all_four_qualification_agree=g.qualifies.nunique() == 1,
                 independent_qualification_agreement_with_main=int((g.loc[list(BATCHES[1:]), "qualifies"] == g.loc[BATCHES[0], "qualifies"]).sum()),
                 pass_fraction_min=float(g.pass_fraction.min()), pass_fraction_max=float(g.pass_fraction.max())))
    stability = pd.DataFrame(stability_rows)
    set_stability_rows = []
    for key, group in default_sets.groupby(["operator", "operator_label", "task", "site", "tolerance"], sort=False):
        g = group.set_index("ensemble_id")
        set_stability_rows.append(dict(zip(["operator", "operator_label", "task", "site", "tolerance"], key)) |
            {f"{batch}_qualified_K": g.loc[batch, "qualified_K"] for batch in BATCHES} |
            {f"{batch}_minimum_K": g.loc[batch, "minimum_K"] for batch in BATCHES} |
            dict(all_four_sets_agree=g.qualified_K.nunique() == 1,
                 all_four_minima_agree=g.minimum_K.astype(str).nunique() == 1))
    set_stability = pd.DataFrame(set_stability_rows)

    # Fix the K nearest the tolerance in the main batch, then compare that same K.
    closest = []
    main = summary[summary.ensemble_id == BATCHES[0]]
    for key, group in main.groupby(["operator", "operator_label", "task", "site", "tolerance"], sort=False):
        g = group.assign(gap=(group.tolerance_threshold_950 - group.tolerance).abs()).sort_values(["gap", "K"])
        row = g.iloc[0]
        match = stability[(stability.operator == row.operator) & (stability.task == row.task) &
                          (stability.site == row.site) & (stability.K == row.K)].iloc[0].to_dict()
        match.update(main_tolerance_threshold_950=float(row.tolerance_threshold_950),
                     main_signed_tolerance_margin=float(row.tolerance - row.tolerance_threshold_950))
        closest.append(match)

    # Assess increases rather than imposing monotonicity on all 21 assessed K.
    transitions = []
    for key, group in summary.groupby(["ensemble_id", "operator", "task", "site"], sort=False):
        records = group.sort_values("K").to_dict("records")
        for lo, hi in zip(records, records[1:]):
            transitions.append(dict(zip(["ensemble_id", "operator", "task", "site"], key)) |
                dict(K_from=lo["K"], K_to=hi["K"], median_from=lo["error_median"], median_to=hi["error_median"],
                     median_increases=hi["error_median"] > lo["error_median"],
                     threshold_from=lo["tolerance_threshold_950"], threshold_to=hi["tolerance_threshold_950"],
                     threshold_increases=hi["tolerance_threshold_950"] > lo["tolerance_threshold_950"],
                     pass_count_from=lo["pass_count"], pass_count_to=hi["pass_count"],
                     qualification_reversal=lo["qualifies"] and not hi["qualifies"]))

    products = {
        "station_task_summary.csv": summary,
        "station_task_summary_main.csv": main,
        "station_window_error_summary.csv": pd.DataFrame(windows),
        "station_window_error_summary_main.csv": pd.DataFrame(windows).query("ensemble_id == 'main_saved_1000'"),
        "station_tolerance_grid.csv": tolerance,
        "station_qualifying_sets_all_tolerances.csv": sets,
        "station_qualifying_sets_default.csv": default_sets,
        "station_qualifying_sets_main.csv": default_sets[default_sets.ensemble_id == BATCHES[0]],
        "station_paired_counts.csv": paired,
        "unit_mean_K10_paired_counts_main.csv": paired[(paired.ensemble_id == BATCHES[0]) & (paired.operator == OPS[3]) & (paired.K == 10)],
        "unit_mean_K10_K15_K21_paired_counts_main.csv": paired[(paired.ensemble_id == BATCHES[0]) & (paired.operator == OPS[3]) & paired.K.isin([10, 15, 21])],
        "station_batch_stability.csv": stability,
        "station_set_stability.csv": set_stability,
        "station_closest_candidate_batch_counts.csv": pd.DataFrame(closest),
        "station_nonmonotonicity_checks.csv": pd.DataFrame(transitions),
    }
    reference_frame = reference.rename("D_reference").reset_index()
    reference_frame["operator_label"] = reference_frame.operator.map(OP_LABEL)
    products["station_reference_distances.csv"] = reference_frame

    # Full old-grid-compatible tolerance scan, now calculated separately per station.
    if include_sweep:
        distance_grid, surface_grid = np.arange(101) / 2000, np.arange(101) / 500
        sweep, compact = [], []
        for (op, site, k), g in frames[BATCHES[0]].groupby(["operator", "site", "K"], sort=False):
            d, s = g.D_absolute_deviation.to_numpy(), g.E_both_surfaces.to_numpy()
            # A value first contributes at the first inclusive threshold >= that value.
            di = np.searchsorted(distance_grid, d, side="left")
            si = np.searchsorted(surface_grid, s, side="left")
            histogram = np.bincount(di * 102 + si, minlength=102 * 102).reshape(102, 102)
            both = histogram.cumsum(axis=0).cumsum(axis=1)[:101, :101]
            dc = np.searchsorted(np.sort(d), distance_grid, side="right")[:, None]
            sc = np.searchsorted(np.sort(s), surface_grid, side="right")[None, :]
            d_only, s_only = dc - both, sc - both
            neither = N - dc - sc + both
            check(f"tolerance scan {op}/{site}/{k}: partition and nonnegativity",
                  np.all(both + d_only + s_only + neither == N) and
                  min(both.min(), d_only.min(), s_only.min(), neither.min()) >= 0, 10201)
            # Independently reconstruct fixed nine-point sensitivity cells and boundaries.
            audit_points = {(i, j) for i in (0, 10, 20, 40, 100) for j in (0, 25, 50, 75, 100)}
            for i, j in audit_points:
                dp, sp = d <= distance_grid[i], s <= surface_grid[j]
                observed = [int((dp & sp).sum()), int((dp & ~sp).sum()), int((~dp & sp).sum()), int((~dp & ~sp).sum())]
                expected_counts = [int(x[i, j]) for x in (both, d_only, s_only, neither)]
                check(f"tolerance scan {op}/{site}/{k}/{i}/{j}: direct paired count", observed == expected_counts, N)
            td, ts = np.meshgrid(distance_grid, surface_grid, indexing="ij")
            frame = pd.DataFrame(dict(ensemble_id=BATCHES[0], operator=op, operator_label=OP_LABEL[op], site=site, K=int(k),
                                      n=N, distance_tolerance=td.ravel(), surface_tolerance=ts.ravel(),
                                      both=both.ravel(), distance_only=d_only.ravel(), surface_only=s_only.ravel(), neither=neither.ravel()))
            sweep.append(frame)
            if op == OPS[3] and k == 10:
                compact.append(frame[frame.distance_tolerance.isin([.005, .01, .02]) & frame.surface_tolerance.isin([.05, .1, .15])])
        products["station_paired_tolerance_sweep_main.csv.gz"] = pd.concat(sweep, ignore_index=True)
        products["unit_mean_K10_tolerance_sensitivity.csv"] = pd.concat(compact, ignore_index=True)

    for name, frame in products.items():
        write_csv(frame, output / name)
    manifest.append(dict(file="results/machine/sampling_decision/illustrative_grid.csv", sha256=sha256(SOURCE / "illustrative_grid.csv")))
    manifest.append(dict(file="results/machine/sampling_decision/all_tolerance_thresholds.csv", sha256=sha256(SOURCE / "all_tolerance_thresholds.csv")))
    report = dict(status="PASS", source_rows=1680000, evaluated_K=list(KS), batches_kept_separate=list(BATCHES), source_manifest=manifest,
                  errors="distance=abs(D_sparse-D_reference); both_surfaces=max(E_July,E_December), within station",
                  units="Dimensionless RMS in natural-log CLR coordinates; each surface contains 48 x 64 equally weighted coordinates",
                  recording_amount="K one-minute recordings per station per day per half-hour; 10 dates x 48 slots gives 480 K one-minute recordings per station",
                  acceptance="Original unrounded float64 error <= tolerance; at least 950/1000 arrangements; no acceptance relaxation",
                  error_summary="Median and 2.5/97.5 percentiles across 1000 arrangements within the same batch/target/site/K; linear quantile interpolation is descriptive only",
                  threshold="950th smallest error; no interpolation; empirical pass-rate boundary, not confidence interval",
                  qualification_stability=dict(conditions=len(stability), all_four_agree=int(stability.all_four_qualification_agree.sum()),
                                               independent_vs_main_agreements=int(stability.independent_qualification_agreement_with_main.sum()),
                                               independent_vs_main_comparisons=3 * len(stability)),
                  set_stability=dict(conditions=len(set_stability), all_four_sets_agree=int(set_stability.all_four_sets_agree.sum()),
                                     all_four_minima_agree=int(set_stability.all_four_minima_agree.sum())),
                  outputs={name: len(frame) for name, frame in products.items()}, checks=checks)
    from analysis_notes import render
    (output / "README.md").write_text(render(ROOT), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("status", "source_rows", "qualification_stability", "set_stability", "outputs")}, ensure_ascii=False, indent=2))
    from analyze_joint_stability import recompute
    joint = recompute(ROOT, output)
    report["joint_qualification_stability"] = joint["unit_mean_joint_agreement"]
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--skip-sweep", action="store_true")
    parser.add_argument("--joint-only", action="store_true", help="Summarize paired joint counts and sets from saved dense-K errors only")
    args = parser.parse_args()
    if args.joint_only:
        from analyze_joint_stability import recompute
        recompute(ROOT, args.output)
    else:
        run(args.output, not args.skip_sweep)
