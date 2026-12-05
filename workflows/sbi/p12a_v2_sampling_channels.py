"""Frozen three-channel P12-A view; never substitute the two-channel challenger."""
import numpy as np

from workflows.abacus_tweb.p12a_matched_field_adapter import derive_channels
from workflows.sbi.p12_sampling_loader_v1 import radial_density


def frozen_view(raw, observed, exposure, selection_manifest, cap, rates, stale=False):
    observed = np.asarray(observed)
    if observed.shape != raw["counts"].shape or not np.isfinite(observed).all():
        raise ValueError("Invalid view deposition")
    selection = selection_manifest["selection"]
    density = list(selection["density"])
    density[cap] = radial_density(selection, cap, np.ones(5) if stale else rates)
    derived = derive_channels(dict(raw, counts=observed), dict(selection, density=density),
                              cap, selection_manifest["contrast_epsilon"])
    return np.stack((observed, exposure, derived["log_count_ratio"])).astype("f4")
