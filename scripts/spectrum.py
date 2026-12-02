"""The paper's feature estimator, retained for method transparency.

The reproduction entry point starts from frozen features and does not call this
module. Original WAV files are not included. Input here is an already decoded
60-second float64 waveform; no resampling, calibration, filtering or stitching.
"""
import numpy as np

def mean_band_psd(samples,sample_rate_hz=24000):
    """Average stereo channels, then average Welch density bins in 64 bands.

    Faithfully scoped from 02_extract_spectra.py: periodic Hann, 4096 samples,
    2048 overlap, default nfft=nperseg, constant detrending, one-sided density,
    arithmetic average of periodograms. Band intervals are [lower,upper),
    except the final interval includes its upper endpoint.
    """
    from scipy.signal import welch
    x=np.asarray(samples,dtype=np.float64)
    if sample_rate_hz!=24000 or x.shape[0]!=60*sample_rate_hz:
        raise ValueError('This estimator is restricted to the paper’s 60 s, 24 kHz recordings')
    if x.ndim==2 and x.shape[1]==2:x=x.mean(axis=1)
    if x.ndim!=1 or not np.isfinite(x).all():raise ValueError('Expected finite mono or stereo waveform')
    frequencies,psd=welch(x,fs=float(sample_rate_hz),window='hann',nperseg=4096,noverlap=2048,
        detrend='constant',return_onesided=True,scaling='density',average='mean')
    edges=np.geomspace(200.,11500.,65,dtype=np.float64)
    values=np.empty(64,dtype=np.float64)
    for i,(lower,upper) in enumerate(zip(edges[:-1],edges[1:])):
        selected=(frequencies>=lower)&((frequencies<=upper) if i==63 else (frequencies<upper))
        if not selected.any():raise ValueError('Empty band')
        values[i]=np.mean(psd[selected],dtype=np.float64)
    return values
