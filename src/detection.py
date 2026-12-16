import numpy as np
import pandas as pd

from .config import DetectorSettings

def detect(min_freq, settings=DetectorSettings()):
    """
    予兆検知
    """

    min_freq = np.asarray(min_freq, dtype=float)
    scores = np.full(len(min_freq), np.nan)
    events = np.zeros(len(min_freq), dtype=bool)
    frozen_states = np.zeros(len(min_freq), dtype=bool)

    mean = variance = None
    valid_count = 0
    frozen = False

    for index, value in enumerate(min_freq):
        if not np.isfinite(value):
            frozen_states[index] = frozen
            continue

        if mean is None:
            mean = value
            variance = 0.0
            valid_count = 1
            continue

        if valid_count >= settings.warmup and variance > 0:
            scores[index] = (value - mean) / np.sqrt(variance)

            if frozen and scores[index] < settings.recovery:
                frozen = False
            elif not frozen and scores[index] > settings.threshold:
                frozen = True
                events[index] = True

        if not frozen:
            residual = value - mean
            variance = settings.alpha * residual**2 + (1 - settings.alpha) * variance
            mean = settings.alpha * value + (1 - settings.alpha) * mean

        valid_count += 1
        frozen_states[index] = frozen

    return pd.DataFrame({"z": scores, "event": events, "frozen": frozen_states})
