"""Run analyses or generate figures from the supplied soundscape data."""
from pathlib import Path
import argparse
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['joint', 'summaries', 'figures', 'reconstruction'], required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--output-dir', type=Path, help='Figure output directory outside this package')
    args = parser.parse_args()
    if args.stage == 'figures' and args.output_dir is None:
        parser.error('--stage figures requires --output-dir outside this package')
    def run(name, *extra):
        subprocess.run([sys.executable, '-B', str(ROOT/'scripts'/name), *map(str, extra)], cwd=ROOT, check=True)
    if args.stage == 'joint':
        run('analyze_station_revision.py', '--joint-only')
    elif args.stage == 'figures':
        run('render_current_figures.py', '--output-dir', args.output_dir.resolve())
    elif args.stage == 'summaries':
        run('analyze_station_revision.py')
    elif args.stage == 'reconstruction':
        run('dense_reconstruction.py', '--force', '--workers', args.workers)
        run('analyze_station_revision.py')

if __name__ == '__main__':
    main()
