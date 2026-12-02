"""Resolve imported analysis inputs without duplicating the frozen data package."""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/'results/machine/sampling_decision'
VALIDATION=ROOT/'results/validation'
CACHE=ROOT/'results/cache'

def source_path(source: Path, relative: str) -> Path:
    source=Path(source).resolve()
    if source == ROOT and (ROOT/'data/frozen_spectra.npz').is_file() and relative.startswith('results/machine/fixed_reference/'):
        return ROOT/'outputs/fixed_reference'/Path(relative).name
    if source == ROOT and relative.startswith('data/') and not (ROOT/'data/frozen_spectra.npz').is_file():
        return ROOT/'data_code/soundscape_data_code_zh'/relative
    return source/relative
