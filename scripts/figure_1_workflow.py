"""Figure 1: target-specific reconstruction and paired sample-size qualification.

Waveforms and matrices are analytic schematics, not observations.
No scientific input arrays are read.
"""
from pathlib import Path
import argparse
import json

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
INK = '#29343D'
MID = '#586A75'
EDGE = '#B3C5CE'
RULE = '#DFE8ED'
PALE = '#F0F6F9'
ACC = {'A': '#4C84B5', 'B': '#4C9486', 'C': '#C47262'}
CMAP = LinearSegmentedColormap.from_list(
    'blue_white_coral', ['#3F789F', '#83B3CC', '#C7DFEA', '#FFFFFF',
                         '#F3D2C4', '#E1A089', '#BB6354'], N=257)


def render(output):
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    font = 'STIXGeneral'
    try:
        font_manager.findfont('Times New Roman', fallback_to_default=False)
        font = 'Times New Roman'
    except ValueError:
        pass
    plt.rcParams.update({
        'font.family': font, 'font.size': 13.3, 'mathtext.fontset': 'stix',
        'pdf.fonttype': 42, 'svg.fonttype': 'none', 'figure.facecolor': 'white',
        'savefig.facecolor': 'white', 'svg.hashsalt': 'soundscape-v12-workflow',
    })
    fig = plt.figure(figsize=(10.5, 8.82))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 100), ylim=(-4, 80))
    ax.axis('off')
    texts = []

    def txt(x, y, s, size=13.3, ha='center', weight='normal', color=INK):
        t = ax.text(x, y, s, fontsize=size, ha=ha, va='center', weight=weight,
                    color=color, linespacing=1.13, zorder=10)
        texts.append(t)
        return t

    def line(a, b, color=RULE, lw=.9):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, zorder=2)

    def arrow(a, b):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=11,
                                    shrinkA=0, shrinkB=0, color=MID, lw=1,
                                    zorder=5))

    def soft(x, y, w, h, color=PALE):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                     boxstyle='round,pad=0,rounding_size=.6',
                     facecolor=color, edgecolor='none', zorder=0))

    def heading(y, letter, title):
        ax.add_patch(Circle((3.1, y), 1.65, facecolor=ACC[letter], edgecolor='none'))
        txt(3.1, y, letter, 17.2, weight='bold', color='white')
        txt(6.1, y, title, 17, ha='left', weight='bold')

    def heat(x, y, w, h, phase=0, stack=False):
        t = np.linspace(0, 1, 48)[:, None]
        f = np.linspace(0, 1, 64)[None, :]
        v = ((.14 + .25*np.exp(-((f-.22)/.095)**2)
              + .58*np.exp(-((f-.64)/.12)**2))*np.exp(-((t-.27-phase*.025)/.15)**2)
             + .46*np.exp(-((f-.42)/.10)**2)*np.exp(-((t-.76+phase*.020)/.13)**2)
             + .035*np.sin(t*22+f*13+phase))
        v -= v.mean(axis=1, keepdims=True)
        if stack:
            for offset in (1.2, .9, .6, .3):
                ax.add_patch(Rectangle((x-offset, y+offset), w, h,
                             facecolor='#EEF4F7', edgecolor=EDGE, lw=.6, zorder=2))
        ax.pcolormesh(np.linspace(x, x+w, 65), np.linspace(y+h, y, 49), v,
                      cmap=CMAP, norm=TwoSlopeNorm(vmin=-.33, vcenter=0, vmax=.50),
                      shading='flat', linewidth=0, zorder=3)
        ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=EDGE, lw=.75, zorder=4))

    # A: aligned workflow; both rows share the closure/CLR step.
    heading(77.1, 'A', 'From recording clips to diel spectral matrices')
    txt(11.0, 72.2, 'Recording clips', 14.1, weight='bold')
    txt(45.1, 72.2, 'Four statistical targets', 14.1, weight='bold')
    txt(78.7, 72.2, 'Daily\nmatrices', 14.1, weight='bold')
    txt(93.7, 72.2, 'Window\nmatrix', 14.1, weight='bold')
    u = np.linspace(0, 1, 160)
    for k, x in enumerate((2.7, 8.5, 14.3)):
        soft(x, 58.0, 4.6, 6.4)
        wave = np.sin(u*(95+4*k))*(.08+.8*np.exp(-((u-.46)/.23)**2))
        ax.plot(x+.3+4*u, 61.2+1.65*wave, lw=.7, color=ACC['A'])
    txt(11.0, 54.7, r'$K$ clips', 14.0)
    txt(11.0, 51.5, r'Welch PSD $\rightarrow x_i$', 13.3)
    arrow((20.5, 61.2), (24.5, 61.2))
    txt(44.6, 69.0, 'Median', 13.2)
    txt(58.0, 69.0, 'Mean', 13.2)
    soft(25.8, 61.7, 38.7, 5.8)
    soft(25.8, 54.9, 38.7, 5.8)
    txt(27.2, 64.6, 'Original\nscale', 12.7, ha='left', color=MID)
    txt(44.6, 64.6, r'$\mathrm{med}_{i}\,x_i$', 15.0)
    txt(58.0, 64.6, r'$n^{-1}\sum_i x_i$', 15.0)
    txt(27.2, 57.8, 'Normalized', 12.7, ha='left', color=MID)
    txt(44.6, 57.8, r'$\mathrm{med}_{i}\,p_i$', 15.0)
    txt(58.0, 57.8, r'$n^{-1}\sum_i p_i$', 15.0)
    txt(45.1, 51.5, r'$p_i=C(x_i),\quad C(v)=v/\sum_f v_f$', 13.2)
    # Bracket, rather than an arrow attached to only the original-scale row.
    for a, b in [((65.4, 64.6), (67, 64.6)), ((65.4, 57.8), (67, 57.8)),
                 ((67, 57.8), (67, 64.6))]:
        line(a, b, MID, 1)
    arrow((67, 61.2), (72.5, 61.2))
    txt(69.5, 67.2, r'$C\rightarrow\mathrm{CLR}$', 13.4)
    heat(74, 58.0, 9.4, 6.4, stack=True)
    arrow((84.4, 61.2), (87.8, 61.2))
    heat(89, 58.0, 9.4, 6.4, phase=.5)
    txt(78.7, 54.7, r'$48\times64$', 14.4)
    txt(93.7, 54.7, r'$M_w$', 15.0)
    line((1.3, 47.8), (98.7, 47.8))

    # B: paired tasks, each relative to its own target-specific full baseline.
    heading(44.8, 'B', 'Two reconstruction tasks with fixed baselines')
    txt(25, 40.5, 'Diel structure reconstruction', 14.0, weight='bold')
    txt(75, 40.5, 'Between-window distance reconstruction', 14.0, weight='bold')
    line((50, 22.3), (50, 38.2), RULE, 1)
    heat(8.4, 32.5, 10.7, 4.9, phase=.7)
    heat(30.9, 32.5, 10.7, 4.9)
    txt(25, 35.0, r'$-$', 19, color=MID)
    txt(13.75, 30.6, r'$\hat M_w$', 15.0)
    txt(36.25, 30.6, r'$M_w^{\star}$', 15.0)
    txt(25, 27.2, r'$E_w=\mathrm{RMS}(\hat M_w-M_w^{\star})$', 14.5)
    txt(25, 23.6, r'$e_{\mathrm{surface}}=\max(E_J,E_D)$', 15.0)
    txt(75, 35.0, r'$D^{\star}=\mathrm{RMS}(M_J^{\star}-M_D^{\star})$', 14.8)
    txt(75, 29.3, r'$\hat D=\mathrm{RMS}(\hat M_J-\hat M_D)$', 14.8)
    txt(75, 23.6, r'$\delta=\hat D-D^{\star},\quad e_{\mathrm{distance}}=|\delta|$', 15.0)
    line((1.3, 20.7), (98.7, 20.7))

    # C: preserve marginal versus paired joint events, then the K-level rule.
    heading(17.7, 'C', 'Paired evaluation and qualifying sample sizes')
    soft(2.3, 5.3, 45.3, 8.0)
    soft(52.4, 5.3, 45.3, 8.0)
    txt(25, 11.6, 'Single-task pass', 14.0, weight='bold')
    txt(75, 11.6, 'Joint pass in the same draw', 14.0, weight='bold')
    txt(25, 9.0, r'Distance: $e_{\mathrm{distance}}\leq\varepsilon_D=0.01$', 13.1)
    txt(25, 6.7, r'Structure: $e_{\mathrm{surface}}\leq\varepsilon_S=0.10$', 13.1)
    txt(75, 7.9, r'$e_{\mathrm{distance}}\leq\varepsilon_D$ and $e_{\mathrm{surface}}\leq\varepsilon_S$', 13.3)
    # A shared horizontal band keeps both event types tied to the full rule.
    soft(2.3, -2.0, 95.4, 5.1, color='#F5F7F9')
    for x in (25, 75):
        arrow((x, 5.1), (x, 3.3))
    txt(19.5, .55, r'Empirical pass rate $\geq95\%$', 13.5)
    arrow((32.0, .55), (39.0, .55))
    txt(55.0, .55, r'Complete qualifying $K$ set', 13.5)
    arrow((70.8, .55), (76.5, .55))
    txt(87.0, .55, 'Minimum (if any)', 13.5)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = [t.get_window_extent(renderer) for t in texts]
    overlaps = [(texts[i].get_text(), texts[j].get_text())
                for i, a in enumerate(bounds) for j, b in enumerate(bounds)
                if i < j and a.overlaps(b)]
    outside = [texts[i].get_text() for i, b in enumerate(bounds)
               if b.x0 < 0 or b.y0 < 0 or b.x1 > fig.bbox.width or b.y1 > fig.bbox.height]
    assert not overlaps, overlaps
    assert not outside, outside
    report = dict(font=font, size_inches=list(fig.get_size_inches()), dpi=600,
                  text_overlaps=overlaps, text_outside_canvas=outside,
                  scientific_data_recomputed=False, empirical_inputs=[],
                  schematic_note='Analytic waveform/matrices; no empirical data depicted.',
                  target_branches='Both rows feed closure then CLR after aggregation.',
                  acceptance='Inclusive unrounded thresholds; paired AND; >=950/1000; each K and batch separate.')
    for ext in ('png', 'pdf', 'svg'):
        meta = {'Title': 'Figure 1 Spectral reconstruction and sampling sufficiency'}
        if ext == 'pdf':
            meta.update(CreationDate=None, ModDate=None, Subject='Method schematic')
        elif ext == 'svg':
            meta.update(Date=None, Description='Method schematic')
        fig.savefig(output.with_suffix('.'+ext), dpi=600, metadata=meta)
    plt.close(fig)
    print('Figure 1 written to '+str(output))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'figures/current/Main/Figure_1')
    args = parser.parse_args()
    render(args.output)
