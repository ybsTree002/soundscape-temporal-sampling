"""Shared numerical definitions for the current four-target, two-task analysis.

These functions preserve the operation order of the original implementation.
They do not generate schedules or run historical diagnostic workflows.
"""
import numpy as np

OPS = ('coordinatewise_median', 'coordinatewise_arithmetic_mean',
       'unit_sum_coordinatewise_median', 'unit_sum_arithmetic_mean')
LEGACY_KS = (1, 2, 3, 5, 10, 15, 21)  # Reconciliation with the saved early outputs only.


def project(x):
    return x - x.mean(axis=-1, keepdims=True)


def close(x):
    return x / x.sum(axis=-1, keepdims=True)


def aggregate(selected, operator):
    """Input axes: station, date, slot, recording, frequency."""
    if not np.isfinite(selected).all() or np.any(selected <= 0):
        raise ValueError('Only complete positive recording vectors may be selected')
    x = close(selected) if operator in OPS[2:] else selected
    x = np.median(x, axis=3) if operator in (OPS[0], OPS[2]) else np.mean(x, axis=3)
    return project(np.log(x))


def select(raw, offsets):
    indices = np.broadcast_to(offsets[:, None, :, :, None],
        (raw.shape[0], raw.shape[1], raw.shape[2], offsets.shape[-1], raw.shape[-1]))
    return np.take_along_axis(raw, indices, axis=3)


def rms(x):
    return np.sqrt(np.mean(x*x, axis=(-2, -1)))


def windows(daily):
    # Preserve both projections, including the original floating-point ordering.
    return np.stack([project(project(np.median(daily[:, s:s+5], axis=1))) for s in (0, 5)], axis=1)


def reference(data):
    daily = np.empty((4, 5, 10, 48, 64))
    for s in range(5):
        for t in range(48):
            offsets = np.flatnonzero(data['common_mask'][s, t])
            x = np.take(data['psd'][s, :, t, :], offsets, axis=1)[None, :, None, :, :]
            for oi, op in enumerate(OPS):
                daily[oi, s, :, t] = aggregate(x, op)[0, :, 0]
    return np.stack([windows(y) for y in daily])
