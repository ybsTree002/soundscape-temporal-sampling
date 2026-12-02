"""Render site-level figures from saved full-precision station metrics.

Figures 2 and 5 show task errors and pass rates across K;
Figure 3 shows paired task errors at K=10.
No PSD, random schedules, reference surfaces, or scientific inputs are changed.
"""
from pathlib import Path
import argparse
import hashlib
import json
import string

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = None  # Set by the caller before exporting figures.
RAW = ROOT/'results/machine/sampling_decision/station_metrics_main_saved_1000.csv.gz'
SUMMARY = ROOT/'results/machine/station_revision/station_task_summary_main.csv'
KS = list(range(1, 22))
K_TICKS = [1, 5, 10, 15, 21]
SITES = ['4-3', '5-1', '6-5', '6-8', '7-3']
OPS = ['coordinatewise_median', 'coordinatewise_arithmetic_mean',
       'unit_sum_coordinatewise_median', 'unit_sum_arithmetic_mean']
TITLES = ['Original-scale\nmedian', 'Original-scale\nmean', 'Normalized\nmedian', 'Normalized\nmean']
# Clear, moderately muted colours; avoid grey-brown mixing while retaining soft hues.
STYLE = {
    '4-3': dict(color='#4C84B5', marker='o', linestyle='-'),
    '5-1': dict(color='#D7806B', marker='s', linestyle='--'),
    '6-5': dict(color='#57A593', marker='^', linestyle='-.'),
    '6-8': dict(color='#9B88B5', marker='D', linestyle=':'),
    '7-3': dict(color='#B9954B', marker='v', linestyle=(0, (5, 2, 1, 2, 1, 2))),
}
TASKS = [('distance', 'D_absolute_deviation', .01),
         ('both_surfaces', 'E_both_surfaces', .10)]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def configure():
    plt.rcParams.update({
        'font.family': ['Times New Roman', 'DejaVu Serif'],
        'font.size': 9, 'axes.labelsize': 9.2, 'axes.titlesize': 9.4,
        'xtick.labelsize': 8, 'ytick.labelsize': 8,
        'text.color': '#29343D', 'axes.labelcolor': '#29343D',
        'axes.edgecolor': '#52616B', 'xtick.color': '#52616B', 'ytick.color': '#52616B',
        'lines.solid_capstyle': 'round', 'lines.dash_capstyle': 'round',
        'axes.linewidth': .65, 'xtick.major.width': .65, 'ytick.major.width': .65,
        'mathtext.fontset': 'stix', 'pdf.fonttype': 42, 'ps.fonttype': 42,
        'svg.fonttype': 'none', 'svg.hashsalt': 'per-site-revision',
        'figure.facecolor': 'white', 'savefig.facecolor': 'white',
    })


def checked_data():
    from analyze_station_revision import load_dense_frame
    raw = load_dense_frame('main_saved_1000')
    summary = pd.read_csv(SUMMARY, float_precision='round_trip')
    assert len(raw) == 420000
    assert not raw.duplicated(['operator', 'site', 'K', 'arrangement_id']).any()
    np.testing.assert_allclose(raw.E_both_surfaces,
                               np.maximum(raw.E_July, raw.E_December), rtol=0, atol=0)
    np.testing.assert_allclose(raw.D_absolute_deviation,
                               np.abs(raw.D_signed_deviation), rtol=0, atol=0)
    assert len(summary) == 840
    for (op, site, k), group in raw.groupby(['operator', 'site', 'K']):
        assert len(group) == 1000 and group.arrangement_id.nunique() == 1000
        for task, column, tolerance in TASKS:
            row = summary[(summary.operator == op) & (summary.site == site) &
                          (summary.K == k) & (summary.task == task)]
            assert len(row) == 1
            row = row.iloc[0]
            values = group[column].to_numpy()
            expected = np.quantile(values, [.025, .5, .975], method='linear')
            np.testing.assert_allclose(expected,
                row[['error_p025', 'error_median', 'error_p975']].astype(float), rtol=0, atol=1e-15)
            assert int((values <= tolerance).sum()) == row.pass_count
            assert row.pass_fraction == row.pass_count / 1000
    return raw, summary


def k_axis(ax):
    ax.set_xscale('linear')
    ax.set_xlim(.4, 21.6)
    ax.xaxis.set_major_locator(FixedLocator(K_TICKS))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, pos: str(int(value))))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(length=2.5, pad=2.5)
    ax.grid(axis='y', color='#EDF1F4', linewidth=.45, zorder=0)


def station_legend(fig, y=.065):
    handles = [Line2D([], [], **STYLE[site], lw=1.25, ms=3.8,
                      markerfacecolor='white', markeredgewidth=.9) for site in SITES]
    fig.legend(handles, ['Site '+site for site in SITES], loc='lower center',
               bbox_to_anchor=(.5, y), ncol=5, frameon=False, fontsize=8.5,
               columnspacing=1.6, handlelength=2.2, handletextpad=.55)


def geometry_check(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ignored = set()
    for ax in fig.axes:
        for axis, limits in [(ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())]:
            low, high = sorted(limits)
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not low - 1e-12 <= tick.get_loc() <= high + 1e-12:
                    ignored.update([id(tick.label1), id(tick.label2)])
    outside = []
    for artist in fig.findobj(Text):
        if artist.get_visible() and artist.get_text() and id(artist) not in ignored:
            bounds = artist.get_window_extent(renderer)
            if bounds.width and bounds.height and (
                bounds.x0 < -.5 or bounds.y0 < -.5 or
                bounds.x1 > fig.bbox.width + .5 or bounds.y1 > fig.bbox.height + .5):
                outside.append(artist.get_text())
    assert not outside, outside
    for legend in fig.legends:
        bounds = legend.get_window_extent(renderer)
        assert all(not bounds.overlaps(ax.get_window_extent(renderer)) for ax in fig.axes)
        labels = [text.get_window_extent(renderer) for text in legend.get_texts()]
        assert all(not a.overlaps(b) for i, a in enumerate(labels) for b in labels[i+1:])
    return {'text_bounds': 'PASS', 'legend_overlaps': 'NONE'}


def export(fig, filename, record):
    record.update(geometry_check(fig))
    # Crop excess outer whitespace without rescaling panels, text, or legends.
    # Reuse one physical bounding box across raster and vector exports.
    # Measure legend entries, excluding the invisible legend-frame padding.
    edge_artists = list(fig.texts)
    for legend in fig.legends:
        edge_artists.extend(legend.get_texts() + legend.get_lines())
    padding = record.get('outer_padding_inches', .06)
    export_bounds = fig.get_tightbbox(
        fig.canvas.get_renderer(), bbox_extra_artists=edge_artists).padded(padding)
    record['layout_size_inches'] = fig.get_size_inches().tolist()
    record['size_inches'] = [export_bounds.width, export_bounds.height]
    record['outer_padding_inches'] = padding
    record['dpi'] = 600
    record['files'] = {}
    for ext in ['png', 'pdf', 'svg']:
        meta = {'CreationDate': None, 'ModDate': None} if ext == 'pdf' else {'Date': None} if ext == 'svg' else None
        path = OUT/(filename+'.'+ext)
        fig.savefig(path, dpi=600, bbox_inches=export_bounds, metadata=meta)
        record['files'][path.name] = sha(path)
    plt.close(fig)
    return record


def curves(summary, kind):
    # Plot all 21 tested K values.
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 5.5), sharex=True, sharey='row')
    fig.subplots_adjust(left=.105, right=.985, top=.89, bottom=.205,
                        wspace=.22, hspace=.42)
    plotted = []
    for row, (task, column, tolerance) in enumerate(TASKS):
        task_summary = summary[summary.task == task]
        for col, (op, title) in enumerate(zip(OPS, TITLES)):
            ax = axes[row, col]
            for site_index, site in enumerate(SITES):
                series = task_summary[(task_summary.operator == op) & (task_summary.site == site)].sort_values('K')
                assert series.K.tolist() == KS
                x = series.K.to_numpy()
                if kind == 'error':
                    y = series.error_median
                else:
                    y = series.pass_fraction
                line, = ax.plot(x, y, **STYLE[site], lw=1.15, ms=2.6,
                               markevery=None, markerfacecolor='white',
                               markeredgewidth=.9)
                np.testing.assert_array_equal(line.get_xdata(), x)
                np.testing.assert_array_equal(line.get_ydata(), y)
                plotted.append(dict(task=task, operator=op, site=site,
                                    n_values=len(x), marker_K=x.tolist()))
            k_axis(ax)
            # Retain the existing A-D distance / E-H structure mapping.
            ax.set_title(string.ascii_uppercase[row*4+col],
                         loc='left', fontweight='bold', pad=5)
            if row == 0:
                box = ax.get_position()
                fig.text((box.x0+box.x1)/2, .94, title,
                         ha='center', va='center', fontsize=9.2)
            if kind == 'error':
                ax.set_yscale('log')
                ax.yaxis.set_minor_locator(NullLocator())
                lower = task_summary.error_median.min() * .8
                upper = task_summary.error_median.max() * 1.22
                ax.set_ylim(lower, upper)
                if row == 1:
                    ax.yaxis.set_major_locator(FixedLocator([.04, .06, .10, .20, .40]))
                    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, pos: format(value, '.2f')))
            else:
                ax.set_ylim(-.035, 1.06)
                ax.set_yticks([0, .25, .5, .75, 1])
                ax.axhline(.95, color='#706D65', lw=.8, ls=(0, (2, 2)), zorder=1)
                if col == 0:
                    ax.text(.025, .95, '95%', transform=ax.get_yaxis_transform(),
                            ha='left', va='bottom', fontsize=7.5, color='#706D65',
                            bbox=dict(facecolor='white', edgecolor='none', alpha=.95, pad=.2))
        box = axes[row, 0].get_position()
        label = (r'Median distance error $|\delta|$' if row == 0 else 'Median diel structure error') if kind == 'error' else (
            'Distance empirical pass rate\n' + r'($\varepsilon_D=0.01$)' if row == 0 else 'Diel structure empirical pass rate\n' + r'($\varepsilon_S=0.10$)')
        fig.text(.025, (box.y0+box.y1)/2, label, rotation=90,
                 va='center', ha='center', fontsize=9)
    fig.supxlabel(r'Sample size, $K$ (60-s clips per half-hour slot)', y=.125, fontsize=9)
    station_legend(fig)
    filename = 'Figure_2' if kind == 'error' else 'Figure_5'
    return export(fig, filename, {
        'manuscript_figure': 2 if kind == 'error' else 5,
        'outer_padding_inches': .06,
        'statistic': 'median across 1,000 random draws; no percentile shading' if kind == 'error' else 'number of passing draws / 1,000, computed separately for each site',
        'x_axis': 'all integer K=1..21; linear spacing; connectors are visual guides',
        'y_axis': 'logarithmic' if kind == 'error' else 'linear empirical fraction',
        'panels': '2 rows: distance A-D / diel structure E-H (maximum error across both windows); 4 columns: original-scale median / original-scale mean / normalized median / normalized mean',
        'markers': 'station-specific open symbols at all 21 K values; marker size 2.6 pt, edge width 0.9 pt',
        'plotted_series': plotted,
        'reference_line': None if kind == 'error' else 'required empirical pass rate = 0.95',
        'station_style': {site: {key: str(value) for key, value in STYLE[site].items()} for site in SITES},
        'legend': 'bottom horizontal centered',
    })


def paired(raw):
    data = raw[(raw.operator == OPS[3]) & (raw.K == 10)]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.7), sharex=True, sharey=True)
    fig.subplots_adjust(left=.105, right=.985, top=.865, bottom=.19,
                        wspace=.28, hspace=.35)
    fig.text(.5, .962, r'Normalized mean  |  $K=10$  |  1,000 random draws per site',
             ha='center', va='top', fontsize=10)
    counts = {}
    for i, site in enumerate(SITES):
        ax = axes.flat[i]
        site_data = data[data.site == site].sort_values('arrangement_id')
        assert len(site_data) == 1000
        x, y = site_data.D_absolute_deviation, site_data.E_both_surfaces
        dpass, spass = x <= .01, y <= .10
        count = {'both': int((dpass & spass).sum()),
                 'distance_only': int((dpass & ~spass).sum()),
                 'surface_only': int((~dpass & spass).sum()),
                 'neither': int((~dpass & ~spass).sum())}
        counts[site] = count
        ax.scatter(x, y, s=7, marker=STYLE[site]['marker'], c=STYLE[site]['color'],
                   alpha=.45, linewidths=0, rasterized=False)
        ax.axvline(.01, color='#666666', ls='--', lw=.85)
        ax.axhline(.10, color='#666666', ls=':', lw=.85)
        for px, py, key in [(.0048, .166, 'distance_only'), (.021, .166, 'neither'),
                            (.0048, .067, 'both'), (.021, .067, 'surface_only')]:
            ax.text(px, py, 'n = '+str(count[key]), ha='center', va='center', fontsize=8,
                    bbox=dict(facecolor='white', alpha=.95, edgecolor='none', pad=.35))
        ax.set_title(string.ascii_uppercase[i]+'  Site '+site, loc='left', fontweight='bold')
        ax.set_xlim(0, .031)
        ax.set_ylim(.06, .173)
        ax.set_xticks([0, .01, .02, .03], ['0', '0.01', '0.02', '0.03'])
        ax.set_yticks([.08, .10, .12, .14, .16])
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(length=2.5, pad=3)
    guide = axes.flat[5]
    guide.set_axis_off()
    guide.text(.5, .93, 'Paired pass/fail outcomes', transform=guide.transAxes,
               ha='center', va='top', fontsize=9, fontweight='bold')
    guide.plot([.49, .49], [.25, .76], transform=guide.transAxes, color='#666666', ls='--', lw=.85)
    guide.plot([.05, .94], [.5, .5], transform=guide.transAxes, color='#666666', ls=':', lw=.85)
    for px, py, label in [(.25, .66, 'Distance only'), (.74, .66, 'Neither passes'),
                          (.25, .34, 'Both pass'), (.74, .34, 'Diel structure\nonly')]:
        guide.text(px, py, label, transform=guide.transAxes, ha='center', va='center', fontsize=8.2)
    guide.text(.5, .1, 'Each point pairs errors from one draw.\nCounts use unrounded errors.',
               transform=guide.transAxes, ha='center', va='center', fontsize=8, color='#555555')
    fig.supxlabel(r'Distance error $|\delta|$', y=.12, fontsize=9)
    fig.supylabel('Diel structure error', x=.023, fontsize=9)
    handles = [Line2D([], [], color='#666666', ls='--', lw=.85),
               Line2D([], [], color='#666666', ls=':', lw=.85)]
    fig.legend(handles, [r'Distance tolerance $\varepsilon_D=0.01$', r'Diel structure tolerance $\varepsilon_S=0.10$'],
               ncol=2, loc='lower center', bbox_to_anchor=(.5, .055),
               frameon=False, fontsize=8.5, columnspacing=2.4, handlelength=2.3)
    return export(fig, 'Figure_3', {
        'manuscript_figure': 3, 'operator': OPS[3], 'K': 10,
        'n_per_site': 1000, 'all_points_shown': True, 'quadrant_counts': counts,
        'pairing': 'same site, K, statistical target, and arrangement_id',
        'y_limits': [.06, .173], 'x_limits': [0, .031],
        'legend': 'bottom horizontal centered',
    })


def main():
    import argparse
    global OUT
    parser = argparse.ArgumentParser(description='Plot Figures 2, 3 and 5 from saved results.')
    parser.add_argument('--output-dir', type=Path, required=True,
                        help='Output directory outside the data/code package')
    OUT = parser.parse_args().output_dir.resolve()
    if OUT.is_relative_to(ROOT):
        parser.error('Choose an output directory outside this data/code folder')
    OUT.mkdir(parents=True, exist_ok=True)
    configure()
    summary = pd.read_csv(SUMMARY, float_precision='round_trip')
    curves(summary, 'error')
    paired(pd.read_csv(RAW, float_precision='round_trip'))
    curves(summary, 'pass')
    print('Figures 2, 3 and 5 written to '+str(OUT))


if __name__ == '__main__':
    main()
