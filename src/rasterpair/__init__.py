"""rasterpair: pre-training raster–label alignment and batch pairing auditor (stdlib only)."""

__version__ = "0.2.1"

from .audit import (  # noqa: E402
    ALL_RULES,
    PairReport,
    Thresholds,
    audit_pair,
    geometric_duplicates,
    normalize_stem,
    pair_files,
    scan,
    split_of,
)
from .raster import Affine, GeoRaster, TiffError, open_raster, read_band, valid_spans  # noqa: E402

__all__ = [
    "ALL_RULES",
    "Affine",
    "GeoRaster",
    "PairReport",
    "Thresholds",
    "TiffError",
    "audit_pair",
    "geometric_duplicates",
    "normalize_stem",
    "open_raster",
    "pair_files",
    "read_band",
    "scan",
    "split_of",
    "valid_spans",
]
