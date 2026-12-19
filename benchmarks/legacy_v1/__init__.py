"""FROZEN reference: rasterpair v1 after the ablation upgrade (oracle for equivalence tests)."""

__version__ = "0.1.0"

from .batch import geometric_duplicates, normalize_stem, pair_files, scan, split_of  # noqa: E402
from .georef import open_raster, valid_spans  # noqa: E402
from .pairaudit import ALL_RULES, Thresholds, audit_pair  # noqa: E402

__all__ = [
    "ALL_RULES", "Thresholds", "audit_pair", "geometric_duplicates", "normalize_stem", "open_raster",
    "pair_files", "scan", "split_of", "valid_spans",
]
