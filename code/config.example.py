"""Runtime HCR configuration. Set HCR_PROFILE before starting the tool."""
import os

HCR_PROFILE = os.getenv("HCR_PROFILE", "enhanced").strip().lower()
PROFILES = {
    "baseline": (0.53, 0.65, "hcr_model.pkl"),
    "enhanced": (0.10, 0.25, "health_requirements_model.pkl"),
}
if HCR_PROFILE not in PROFILES:
    raise ValueError(f"Unknown HCR_PROFILE: {HCR_PROFILE!r}; use baseline or enhanced")
TAU_HCR, TAU_TAG, HCR_MODEL_FILENAME = PROFILES[HCR_PROFILE]
