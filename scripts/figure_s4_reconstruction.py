"""Reproduce current Figure 4 (historical S4) from saved arrangement 1.

The example was fixed before inspecting its errors: site 4-3, K=10,
unit_sum_arithmetic_mean. No random schedules or study results are changed.
Run with Python, NumPy, Pandas and Matplotlib; --data-root points to the
selected standalone data/code package. Outputs: PNG (600 dpi), SVG, PDF, source
matrices and an exact reconciliation record.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
from matplotlib.ticker import NullLocator


def find_data_root():
    local=Path(__file__).resolve().parents[1]
    if (local/'data/frozen_spectra.npz').is_file():
        return local
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "data_code/soundscape_data_code_zh"
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError("Supply --data-root with the frozen code/data directory")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--output-stem", type=Path, help="Explicit PNG/PDF/SVG stem; defaults to Figure_4 in --output-dir")
    parser.add_argument("--preview-stem", type=Path, help="Optional small colour and grayscale preview stem")
    parser.add_argument("--saved-matrices", type=Path, help="Render existing matrices without reconstructing spectra")
    args = parser.parse_args()
    if args.output_dir is None and args.output_stem is None:
        parser.error("Supply --output-dir or --output-stem")
    args.output_dir = args.output_dir or args.output_stem.parent
    if args.saved_matrices is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        matrix_sha_before = sha(args.saved_matrices)
        metrics_path = args.saved_matrices.with_name('figure4_metrics.json')
        metrics_sha_before = sha(metrics_path)
        with np.load(args.saved_matrices, allow_pickle=False) as z:
            ref, sparse, error = z['reference'], z['sparse'], z['error']
            edges = z['band_edges_hz']
        record = json.loads(metrics_path.read_text(encoding='utf-8'))
        np.testing.assert_array_equal(error, sparse-ref)
        plot_record = draw_saved(ref, sparse, error, edges, record['metrics'], args.output_dir,
                                 output_stem=args.output_stem, preview_stem=args.preview_stem)
        assert plot_record['shared_surface_scale'] == record['shared_surface_scale']
        assert plot_record['shared_error_scale'] == record['shared_error_scale']
        assert plot_record['canvas_inches'] == record['canvas_inches']
        assert matrix_sha_before == sha(args.saved_matrices)
        assert metrics_sha_before == sha(metrics_path)
        plot_record.update(status='PASS', saved_matrices=str(args.saved_matrices),
                           saved_matrices_sha256=matrix_sha_before,
                           saved_metrics_sha256=metrics_sha_before,
                           matrices_unchanged=True, metrics_unchanged=True,
                           scales_unchanged=True, sampling_recomputed=False,
                           psd_recomputed=False, word_modified=False,
                           visual_review='Pending separate inspection')
        print(json.dumps({'status':'PASS', 'output':plot_record['output_stem'],
                          'surface_scale':plot_record['shared_surface_scale'],
                          'error_scale':plot_record['shared_error_scale']}, ensure_ascii=False))
        return
    root = (args.data_root or find_data_root()).resolve()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(root / "scripts"))
    from _frozen_inputs import load_inputs
    from spectral_core import OPS, aggregate, select, windows, rms, reference

    # The maintained loaders/functions resolve their own paths to the same root.
    import _frozen_inputs
    assert _frozen_inputs.ROOT.resolve() == root
    op, site, replicate_id, k = "unit_sum_arithmetic_mean", "4-3", 1, 10
    data = load_inputs()
    si = data["sites"].tolist().index(site)
    oi = OPS.index(op)
    with np.load(root / "data/random_schedules_extended.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["sites"], data["sites"])
        offsets = z["schedule_offsets"][replicate_id - 1, ..., :k]
    assert (offsets >= 0).all()
    sparse = windows(aggregate(select(data["psd"], offsets), op))[si]
    with np.load(root / "outputs/fixed_reference/fixed_reference_surfaces.npz",
                 allow_pickle=False) as z:
        np.testing.assert_array_equal(z["sites"], data["sites"])
        assert z["operators"][oi] == op
        ref = z["surfaces"][oi, si]
    # Independent all-candidate reconstruction verifies the saved reference too.
    rebuilt = reference(data)[oi, si]
    np.testing.assert_allclose(rebuilt, ref, rtol=0, atol=1e-12)
    error = sparse - ref
    e = rms(error)
    d, dref = rms(sparse[0] - sparse[1]), rms(ref[0] - ref[1])
    values = dict(E_July=float(e[0]), E_December=float(e[1]),
                  D_sparse=float(d), D_reference=float(dref),
                  D_signed_deviation=float(d-dref), D_absolute_deviation=float(abs(d-dref)))
    metrics_path = root / "outputs/fixed_reference/station_metrics.csv"
    metrics = pd.read_csv(metrics_path, float_precision="round_trip")
    row = metrics[(metrics.site == site) & (metrics.operator == op)
                  & (metrics.replicate_id == replicate_id) & (metrics.K == k)]
    assert len(row) == 1
    for key, value in values.items():
        np.testing.assert_allclose(value, row.iloc[0][key], rtol=0, atol=1e-12)
    for array in (ref, sparse, error):
        assert array.shape == (2, 48, 64) and np.isfinite(array).all()
        np.testing.assert_allclose(array.mean(axis=-1), 0, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(error, sparse - ref)

    draw_saved(ref, sparse, error, data["band_edges_hz"], values, out,
               output_stem=args.output_stem, preview_stem=args.preview_stem)
    surface_limit = float(np.ceil(np.max(np.abs([ref, sparse])) * 2) / 2)
    error_limit = float(np.ceil(np.max(np.abs(error)) * 2) / 2)
    np.savez_compressed(out / "figure4_plot_matrices.npz", reference=ref, sparse=sparse, error=error,
                        selected_offsets_minutes=offsets[si], time_edges_h=np.linspace(0, 24, 49),
                        band_edges_hz=data["band_edges_hz"], band_centers_hz=data["band_centers_hz"])
    record = dict(site=site, operator=op, replicate_id=replicate_id, K=k,
                  metrics=values, shared_surface_scale=[-surface_limit, surface_limit],
                  shared_error_scale=[-error_limit, error_limit], canvas_inches=[7.2,5.0])
    (out / "figure4_metrics.json").write_text(json.dumps(record, indent=2)+'\n', encoding="utf-8")
    print(json.dumps({"metrics":values,"output":str(out)}, ensure_ascii=False))



def draw_saved(ref, sparse, error, band_edges_hz, values, out, *, output_stem=None, preview_stem=None):
    """Render preserved matrices and metric labels; no sampling or PSD calculation."""
    e = [values['E_July'], values['E_December']]
    d, dref = values['D_sparse'], values['D_reference']
    # Preserve geometry and numerical encoding; soften the cool/warm diverging colours.
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "font.size": 9.5, "axes.labelsize": 9.5, "axes.titlesize": 9.5,
                         "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
                         "axes.linewidth": .55, "xtick.major.width": .55,
                         "ytick.major.width": .55, "mathtext.fontset": "stix",
                         "text.color": "#313638", "axes.labelcolor": "#313638",
                         "axes.edgecolor": "#626966", "xtick.color": "#535955",
                         "ytick.color": "#535955",
                         "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
                         "svg.hashsalt": "morandi-reconstruction-example",
                         "savefig.facecolor": "white", "figure.facecolor": "white"})
    anchors = ["#3F789F", "#83B3CC", "#C7DFEA", "#FFFFFF", "#F3D2C4", "#E1A089", "#BB6354"]
    cmap = LinearSegmentedColormap.from_list("clear_blue_white_coral", anchors, N=257)
    srgb = cmap(np.linspace(0, 1, 257))[:, :3]
    linear_rgb = np.where(srgb <= .04045, srgb / 12.92, ((srgb+.055)/1.055)**2.4)
    luminance = linear_rgb @ np.array([.2126, .7152, .0722])
    assert np.all(np.diff(luminance[:129]) > 0)
    assert np.all(np.diff(luminance[128:]) < 0)
    surface_limit = float(np.ceil(np.max(np.abs([ref, sparse])) * 2) / 2)
    error_limit = float(np.ceil(np.max(np.abs(error)) * 2) / 2)
    surface_norm = TwoSlopeNorm(vmin=-surface_limit, vcenter=0, vmax=surface_limit)
    error_norm = TwoSlopeNorm(vmin=-error_limit, vcenter=0, vmax=error_limit)
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.0), sharex=True, sharey=True)
    fig.subplots_adjust(left=.096, right=.984, bottom=.235, top=.845,
                        wspace=.135, hspace=.39)
    fig.text(.5, .981, "Normalized mean  |  Site 4-3  |  Random draw 1", ha="center", va="top")
    fig.text(.5, .939,
             rf"$\widehat D={d:.4f}$     $D^{{\star}}={dref:.4f}$     $|\delta|={abs(d-dref):.4f}$",
             ha="center", va="top")
    titles = ("Full-sample baseline", r"Subset reconstruction ($K=10$)", "Subset minus baseline")
    for c, title in enumerate(titles):
        box = axes[0, c].get_position()
        fig.text((box.x0 + box.x1) / 2, .883, title, ha="center", va="bottom", fontsize=9.5)
    time_edges = np.linspace(0, 24, 49)
    freq_edges = band_edges_hz / 1000
    mats = np.stack([ref, sparse, error], axis=1)
    for r in range(2):
        for c in range(3):
            ax = axes[r, c]
            norm = error_norm if c == 2 else surface_norm
            mesh = ax.pcolormesh(time_edges, freq_edges, mats[r, c].T,
                                 norm=norm, cmap=cmap, shading="flat", rasterized=False)
            ax.set_yscale("log")
            ax.set_ylim(.2, 11.5)
            ax.set_xlim(0, 24)
            ax.set_xticks([0, 6, 12, 18, 24])
            ax.set_yticks([.2, 1, 5, 11.5], ["0.2", "1", "5", "11.5"])
            ax.yaxis.set_minor_locator(NullLocator())
            ax.tick_params(length=2.5, pad=2.5)
            letter = "ABCDEF"[r*3+c]
            ax.set_title(letter + ("  July" if r == 0 else "  December") if c == 0 else letter,
                         loc="left", pad=5, fontweight="bold")
            if c == 2:
                ax.set_title(rf"$E_{{{'J' if r == 0 else 'D'}}}={e[r]:.4f}$", loc="right", pad=5)
            if c == 0:
                ax.set_ylabel("Frequency (kHz)", labelpad=3)
            if r == 1:
                ax.set_xlabel("Time of day (h, UTC+8)", labelpad=3)
            if c == 0:
                surface_mesh = mesh
            elif c == 2:
                error_mesh = mesh
    left, mid, right = [axes[1, c].get_position() for c in range(3)]
    cb1_ax = fig.add_axes([left.x0, .095, mid.x1-left.x0, .020])
    cb2_ax = fig.add_axes([right.x0, .095, right.width, .020])
    cb1 = fig.colorbar(surface_mesh, cax=cb1_ax, orientation="horizontal", ticks=[-4, -2, 0, 2, 4])
    cb2 = fig.colorbar(error_mesh, cax=cb2_ax, orientation="horizontal", ticks=[-1.5, 0, 1.5])
    cb1.set_label("Matrix value (natural-log CLR coordinate)", labelpad=2)
    cb2.set_label("CLR residual (subset minus baseline)", labelpad=2)
    for cb in [cb1, cb2]:
        cb.ax.tick_params(length=2.5, pad=2, labelsize=8.5)
        cb.outline.set_linewidth(.55)
        cb.outline.set_edgecolor('#626966')
    base = Path(output_stem) if output_stem else out / "Figure_4"
    base.parent.mkdir(parents=True, exist_ok=True)
    files = {}
    for ext in ["png", "pdf", "svg"]:
        meta = {"Title": "Figure 4: diel spectral reconstruction against the full-sample baseline"}
        if ext == "pdf": meta.update(CreationDate=None, ModDate=None)
        if ext == "svg": meta["Date"] = None
        fig.savefig(base.with_suffix("."+ext), dpi=600, metadata=meta, bbox_inches=None)
        files[ext] = sha(base.with_suffix('.'+ext))
    if preview_stem:
        from PIL import Image
        preview = Path(preview_stem).with_suffix('.png')
        preview.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview, dpi=180, bbox_inches=None)
        with Image.open(preview) as image:
            image.convert('L').save(preview.with_name(preview.stem+'_grayscale.png'))
    report = dict(manuscript_figure=4, output_stem=str(base), output_sha256=files,
                  metrics=values, colour_anchors=anchors, neutral_zero_colour=anchors[3],
                  negative_branch='blue', positive_branch='coral',
                  branch_luminance_monotonic=True,
                  sampled_luminance_min_max=[float(luminance.min()), float(luminance.max())],
                  shared_surface_scale=[-surface_limit, surface_limit],
                  shared_error_scale=[-error_limit, error_limit],
                  zero_centered_scales=True, panel_shape=list(mats.shape),
                  array_sha256={key:hashlib.sha256(array.tobytes()).hexdigest()
                      for key, array in [('reference',ref),('sparse',sparse),('error',error),('band_edges_hz',band_edges_hz)]},
                  canvas_inches=fig.get_size_inches().tolist(), png_dpi=600,
                  geometry={'left':.096,'right':.984,'bottom':.235,'top':.845,'wspace':.135,'hspace':.39},
                  frequency_axis='log; 0.2–11.5 kHz', time_axis='0–24 h',
                  font='Times New Roman', minimum_font_size_pt=8.5,
                  displayed_distance_error='absolute delta, unchanged')
    plt.close(fig)
    return report


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
