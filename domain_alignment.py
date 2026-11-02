"""Explicit anatomical channel alignment; native order remains the default.

Orders checked against TorchEEG constants for DEAP and SEED. The published
preprocessor selects the right set but leaves SEED in its native ordering.
"""
import numpy as np

DEAP_CHANNELS = ('FP1 AF3 F3 F7 FC5 FC1 C3 T7 CP5 CP1 P3 P7 PO3 O1 OZ PZ '
                 'FP2 AF4 FZ F4 F8 FC6 FC2 CZ C4 T8 CP6 CP2 P4 P8 PO4 O2').split()
SEED_SELECTED_CHANNELS = ('FP1 FP2 AF3 AF4 F7 F3 FZ F4 F8 FC5 FC1 FC2 FC6 T7 C3 CZ '
                         'C4 T8 CP5 CP1 CP2 CP6 P7 P3 PZ P4 P8 PO3 PO4 O1 OZ O2').split()
SEED_TO_DEAP = [SEED_SELECTED_CHANNELS.index(channel) for channel in DEAP_CHANNELS]


def align_features(features, order='native'):
    if order == 'native':
        return features
    if order != 'deap' or features.shape[-1] != 160:
        raise ValueError('Unknown channel order or unexpected feature dimension.')
    return np.asarray(features).reshape(-1, 32, 5)[:, SEED_TO_DEAP].reshape(features.shape)


def align_raw(windows, order='native'):
    if order == 'native':
        return windows
    if order != 'deap' or windows.shape[1] != 32:
        raise ValueError('Unknown channel order or unexpected raw channel dimension.')
    return np.asarray(windows)[:, SEED_TO_DEAP]
