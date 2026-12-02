from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
SITES=['4-3','5-1','6-5','6-8','7-3']
def load_inputs():
    with np.load(ROOT/'data/frozen_spectra.npz',allow_pickle=False) as z:
        data={k:z[k] for k in z.files}
    raw=data['psd'];common=data['common_mask']
    if data['sites'].tolist()!=SITES or raw.shape!=(5,10,48,30,64):
        raise ValueError('Unexpected station/date/slot/offset/band axes')
    valid=np.isfinite(raw).all(axis=-1)
    if not np.array_equal(valid,np.broadcast_to(common[:,None],valid.shape)):
        raise ValueError('Candidate availability must be common to all ten dates')
    if not np.isnan(raw[~valid]).all() or not (raw[valid]>0).all() or valid.sum()!=65770:
        raise ValueError('Invalid positive spectra or missing-position encoding')
    if common.sum(axis=-1).min()<21 or common.sum(axis=-1).max()>30:
        raise ValueError('Unexpected common candidate counts')
    return data
