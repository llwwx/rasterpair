"""Deterministic bipartite image–label pairing over directories / glob patterns."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .georef import RASTER_EXT

ROLE_TOKENS = frozenset(
    {"img", "image", "images", "rgb", "sat", "label", "labels", "lbl", "mask", "masks", "gt", "ann", "anno", "seg"}
)
SPLITS = {"train": "train", "training": "train", "val": "val", "valid": "val", "validation": "val", "test": "test"}
SIDECARS = {".tfw", ".jgw", ".pgw", ".wld", ".aux", ".xml", ".ovr", ".img", ".dat", ".raw", ".bsq"}


def normalize_stem(name: str, strip_tokens: frozenset[str] = ROLE_TOKENS) -> str:
    stem = name
    while True:
        p = Path(stem)
        if p.suffix.lower() in RASTER_EXT | {".gz"}:
            stem = p.stem
        else:
            break
    tokens = [t for t in re.split(r"[^0-9a-z]+", stem.lower()) if t]
    kept = [t for t in tokens if t not in strip_tokens]
    return "_".join(kept or tokens)


def split_of(rel: Path) -> str:
    for part in rel.parts[:-1]:
        s = SPLITS.get(part.lower())
        if s:
            return s
    return ""


def scan(root: str | Path, pattern: str = "**/*") -> list[Path]:
    root = Path(root)
    out = []
    for p in root.glob(pattern):
        if p.is_file() and p.suffix.lower() in RASTER_EXT:
            if p.suffix.lower() == ".hdr" or p.suffix.lower() not in SIDECARS:
                out.append(p)
    return sorted(out, key=lambda q: q.as_posix())


@dataclass
class Pairing:
    pairs: list[tuple[str, str]] = field(default_factory=list)
    orphan_images: list[str] = field(default_factory=list)
    orphan_labels: list[str] = field(default_factory=list)
    collisions: list[dict] = field(default_factory=list)
    cross_split: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def pair_files(
    images: list[Path],
    labels: list[Path],
    image_root: Path,
    label_root: Path,
    strip_tokens: frozenset[str] = ROLE_TOKENS,
) -> Pairing:
    gi: dict[tuple[str, str], list[str]] = defaultdict(list)
    gl: dict[tuple[str, str], list[str]] = defaultdict(list)
    for p in images:
        rel = p.relative_to(image_root)
        gi[(split_of(rel), normalize_stem(p.name, strip_tokens))].append(p.as_posix())
    for p in labels:
        rel = p.relative_to(label_root)
        gl[(split_of(rel), normalize_stem(p.name, strip_tokens))].append(p.as_posix())
    res = Pairing()
    for key in sorted(set(gi) | set(gl)):
        ims = sorted(gi.get(key, []))
        lbs = sorted(gl.get(key, []))
        if len(ims) > 1 or len(lbs) > 1:
            res.collisions.append({"split": key[0], "stem": key[1], "images": ims, "labels": lbs})
        elif ims and lbs:
            res.pairs.append((ims[0], lbs[0]))
        elif ims:
            res.orphan_images.append(ims[0])
        else:
            res.orphan_labels.append(lbs[0])
    by_stem: dict[str, set[str]] = defaultdict(set)
    for split, stem in set(gi) | set(gl):
        by_stem[stem].add(split)
    for stem in sorted(by_stem):
        splits = sorted(s for s in by_stem[stem] if s)
        if len(splits) > 1:
            res.cross_split.append({"stem": stem, "splits": splits, "kind": "name"})
    return res


def footprint_key(r) -> tuple | None:
    if r.affine is None:
        return None
    return (r.crs, r.width, r.height) + tuple(round(v, 6) for v in r.affine.as_tuple())


def geometric_duplicates(rasters: list, splits: list[str]) -> list[dict]:
    """Tiles with identical (CRS, shape, normalized affine) appearing in different splits."""
    groups: dict[tuple, list[tuple[str, str]]] = defaultdict(list)
    for r, s in zip(rasters, splits):
        k = footprint_key(r)
        if k is not None and s:
            groups[k].append((s, r.path))
    out = []
    for k in sorted(groups, key=repr):
        ss = sorted({s for s, _ in groups[k]})
        if len(ss) > 1:
            out.append({"kind": "footprint", "splits": ss, "files": sorted(p for _, p in groups[k])})
    return out
