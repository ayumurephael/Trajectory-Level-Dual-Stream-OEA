"""Audit the frozen ancestry split and window identity used by training and evaluation."""
from itertools import combinations
from collections import defaultdict
import hashlib

import numpy as np

from .data import FAMILIES, PROFILE, PRODUCTION_WIDTHS, ROUND1_EDITION


def _identity(packed_id):
    width, family_id, anc = packed_id >> 40, (packed_id >> 32) & 255, packed_id & 0xffffffff
    return f"{PROFILE}|generic|{width}|{FAMILIES[family_id]}|{anc}".encode("utf8")


def _summarize(table, indices, split_name, formal, descendants, per_cell):
    if indices is None:
        n, f, ancestor = (table[k] for k in ("n", "family", "ancestor"))
        ids = table["id"].copy()
    else:
        n, f, ancestor = (table[k][indices] for k in ("n", "family", "ancestor"))
        ids = table["id"][indices]
    if not len(ids) or np.any(f >= len(FAMILIES)) or not np.isin(n, PRODUCTION_WIDTHS).all():
        raise ValueError(f"empty part or unsupported width/family in {split_name}")
    # width/family/actual ancestor ID together identify an ancestral system.
    packed = (n.astype("u8") << 40) | (f.astype("u8") << 32) | ancestor
    lineages, counts = np.unique(packed, return_counts=True)
    if formal:
        cells, cell_counts = np.unique(lineages >> 32, return_counts=True)
        if (not (counts == descendants).all()
                or len(cells) != len(PRODUCTION_WIDTHS)*len(FAMILIES)
                or not (cell_counts == per_cell).all()):
            raise ValueError(f"lineage or descendant counts disagree in {split_name}")
    low, high = {"train": (0,80), "selection": (80,90), "calibration": (80,90),
                 "test": (90,100)}[split_name]
    for packed_id in lineages.tolist():
        raw = _identity(packed_id)
        bucket = int.from_bytes(hashlib.sha256(raw).digest(), "big") % 100
        if not low <= bucket < high:
            raise ValueError(f"ancestor {raw.decode()} in wrong hash bucket for {split_name}")
    return ids, lineages, dict(
        windows=len(ids), ancestors=len(lineages),
        min_descendants=int(counts.min()), max_descendants=int(counts.max()),
        sorted_packed_ancestry_sha256=hashlib.sha256(lineages.astype(">u8").tobytes()).hexdigest(),
    )


def audit_lineage(train, val, test, select, cal, *, fixture=False):
    """Audit public release indices; return evidence or raise before model selection.

    Production accepts both release editions supported by the shared reader.
    Only rank zero needs to run this CPU-only audit. Pass the exact index arrays
    returned by validation_halves; all validation descendants must be consumed.
    """
    parts = [np.asarray(index) for index in (select, cal)]
    if any(index.ndim != 1 or index.dtype.kind not in "iu" for index in parts):
        raise ValueError("validation membership arrays must contain integer row indices")
    if not np.array_equal(np.sort(np.concatenate(parts)), np.arange(len(val.table))):
        raise ValueError("selection and calibration must partition validation rows exactly")
    train_descendants = 16 if train.meta.get("training_edition") == ROUND1_EDITION else 64
    specifications = (
        ("train", train, None, train_descendants, 3750),
        ("selection", val, parts[0], 16, 375),
        ("calibration", val, parts[1], 16, 375),
        ("test", test, None, 16, 750),
    )
    id_groups, ancestries, summaries = [], {}, {}
    for name, data, indices, multiplicity, quota in specifications:
        ids, keys, summary = _summarize(data.table, indices, name, not fixture, multiplicity, quota)
        summary["source_manifest_sha256"] = data.meta["manifest_sha256"]
        summaries[name] = summary
        id_groups.append(ids)
        ancestries[name] = keys
    intersections = {}
    for a,b in combinations(ancestries,2):
        common = np.intersect1d(ancestries[a], ancestries[b], assume_unique=True)
        intersections[f"{a}/{b}"] = len(common)
        if len(common):
            raise ValueError(f"overlapping ancestral lineages in {a} and {b}: {len(common)}")
    # Check the identities of selection/calibration, not only their separation.
    validation_cells = defaultdict(list)
    for part in ("selection", "calibration"):
        for key in ancestries[part].tolist():
            validation_cells[key >> 32].append((hashlib.sha256(_identity(key)).hexdigest(), key))
    expected_selection = set()
    for cell, members in validation_cells.items():
        count = len(members)
        take = int(cell % 2 == 0) if count == 1 else count // 2
        expected_selection.update(key for _,key in sorted(members)[:take])
    if expected_selection != set(ancestries["selection"].tolist()):
        raise ValueError("validation ancestries differ from frozen selection/calibration assignment")
    ids = np.concatenate(id_groups)
    ids.sort()
    if np.any(ids[1:] == ids[:-1]):
        raise ValueError("duplicate window IDs detected across release rows")
    return dict(profile=PROFILE, partitions=summaries, pairwise_intersections=intersections,
                total_unique_window_ids=len(ids),
                sorted_window_ids_sha256=hashlib.sha256(memoryview(ids).cast("B")).hexdigest())
