"""Generate Figures 1–5 from supplied data and saved matrices."""
from pathlib import Path
import argparse
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ('1', '2', '3', '4', '5')

def run(figures, directory):
    directory = directory.resolve()
    if directory.is_relative_to(ROOT):
        raise ValueError('Choose an output directory outside this data/code folder')
    (directory/'Main').mkdir(parents=True, exist_ok=True)
    def call(*args):
        subprocess.run([sys.executable, '-B', *map(str, args)], cwd=ROOT, check=True)
    if '1' in figures:
        call(ROOT/'scripts/figure_1_workflow.py', '--output', directory/'Main/Figure_1')
    if any(n in figures for n in ('2', '3', '5')):
        import plot_station_revision as p
        p.configure()
        p.OUT = directory/'Main'
        summary = p.pd.read_csv(p.SUMMARY, float_precision='round_trip')
        if '2' in figures:
            p.curves(summary, 'error')
        if '3' in figures:
            p.paired(p.pd.read_csv(p.RAW, float_precision='round_trip'))
        if '5' in figures:
            p.curves(summary, 'pass')
    if '4' in figures:
        call(ROOT/'scripts/figure_s4_reconstruction.py',
             '--saved-matrices', ROOT/'results/machine/figure4_plot_matrices.npz',
             '--output-stem', directory/'Main/Figure_4')
    print('Figures written to '+str(directory/'Main'))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--figures', nargs='+', choices=FIGURES, default=list(FIGURES))
    parser.add_argument('--output-dir', type=Path, required=True,
                        help='Figure output directory outside this data/code folder')
    args = parser.parse_args()
    run(args.figures, args.output_dir)

if __name__ == '__main__':
    main()
