"""Continuous inputs and grid-independent truth labels. All times here are minutes."""

import numpy as np
from scipy.signal import find_peaks


def history(
    t, center, width, amplitude, skew=1.0, separation=0.0, ratio=0.7, shape="gaussian"
):
    def pulse(c, w):
        x = (t - c) / np.where(t < c, w, w * skew)
        if shape == "gaussian":
            return np.exp(-x * x)
        if shape == "lorentz":
            return 1 / (1 + x * x) ** 2
        if shape == "absorption":
            # Difference of exponentials, shifted so its mode is at c.
            z = np.maximum(0.0, (t - c) / w + np.log(4) / 0.75)
            return (np.exp(-z / 4) - np.exp(-z)) / (4 ** (-1 / 3) - 4 ** (-4 / 3))
        raise ValueError(shape)

    if separation == 0:
        return amplitude * pulse(center, width)
    return amplitude * (
        pulse(center - separation / 2, width)
        + ratio * pulse(center + separation / 2, width * 1.15)
    )


def peaks(t, y, prominence=0.004):
    indices, props = find_peaks(y, prominence=prominence)
    return np.asarray(t)[indices], props["prominences"]


def matched(times, truth, tolerance=20.0):
    return len(times) == len(truth) and bool(
        np.all(np.abs(np.sort(times) - np.sort(truth)) <= tolerance)
    )
