"""Central configuration and path handling for LeakProof."""
from dataclasses import dataclass
from pathlib import Path

import os

ROOT = Path(os.getenv(
    "LEAKPROOF_DATA_DIR",
    str(Path(__file__).resolve().parents[1] / "data")
)).resolve()
# ---- Watermark parameters -------------------------------------------------
PAYLOAD_BITS = 64          # truncated HMAC-SHA256 -> 64-bit fingerprint
WM_DELTA = 40.0            # QIM step in the DCT domain (higher = more robust, more visible; ~40 dB PSNR at 40)
WM_VERSION = "dct-qim-v3"   # bump when the embedding layout changes; older registrations must be re-issued
MIN_IMAGE_SIDE = 256       # minimum side length (pixels) for embedding

# ---- Decision thresholds ---------------------------------------------------
ATTRIBUTE_P_VALUE = 1e-6   # Bonferroni-adjusted binomial p-value needed to attribute
NOT_DETECTED_P_VALUE = 1e-2  # above this -> "watermark not detected"
MIN_MARGIN_BITS = 10       # best candidate must beat the runner-up by this many bits

WATERMARK_PRESENT_COHERENCE = 0.15  # vote coherence above this => some QIM watermark is present
                                    # (calibrated: unmarked real images <= 0.083, marked >= 0.28 typically)

# ---- Image matching thresholds (calibrate with run_experiments.py!) --------
RESNET_KNOWN_THRESHOLD = 0.80   # cosine similarity above which an image counts as "known"
SIFT_KNOWN_INLIERS = 15         # RANSAC inliers above which an image counts as "known"


@dataclass
class Paths:
    """All file-system locations, relative to a root so tests can use temp dirs."""
    root: Path = ROOT

    def __post_init__(self):
        self.root = Path(self.root)

    @property
    def originals(self): return self.root / "originals"

    @property
    def watermarked(self): return self.root / "watermarked"

    @property
    def suspicious(self): return self.root / "suspicious"

    @property
    def embeddings(self): return self.root / "embeddings"

    @property
    def registry_dir(self): return self.root / "registry"

    @property
    def issuance(self): return self.registry_dir / "issuance.json"

    @property
    def public_key(self): return self.registry_dir / "public_key.pem"

    @property
    def keys_dir(self): return self.root / "keys"

    @property
    def private_key(self): return self.keys_dir / "private_key.pem"

    @property
    def hmac_secret(self): return self.keys_dir / "hmac_secret.key"

    @property
    def results(self): return self.root / "results"

    @property
    def heatmaps(self): return self.results / "heatmaps"

    @property
    def reports(self): return self.results / "reports"

    @property
    def experiments(self): return self.results / "experiments"

    def ensure(self):
        for p in (self.originals, self.watermarked, self.suspicious, self.embeddings,
                  self.registry_dir, self.keys_dir, self.heatmaps, self.reports,
                  self.experiments):
            p.mkdir(parents=True, exist_ok=True)
        return self


PATHS = Paths(ROOT)
