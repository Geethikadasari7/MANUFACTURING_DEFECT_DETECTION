"""Leakage-resistant stratified group splitting for multi-label manufacturing data."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.config import DEFECT_CATEGORIES, RANDOM_SEED
from src.data.schema import encode_defect_labels, normalize_for_dedup


def _canonical_tokens_for_grouping(text: str) -> set[str]:
    """Canonicalize maintenance abbreviations, plurals, and slot numbers for leak-free grouping."""
    norm = normalize_for_dedup(text)
    # Expand common industrial abbreviations & strip slot/side markers so paraphrases cluster together
    replacements = {
        r"\beng\b": "engine",
        r"\bcyl\b": "cylinder",
        r"\bl\s+h\b": "side",
        r"\br\s+h\b": "side",
        r"\bleft\s+hand\b": "side",
        r"\bright\s+hand\b": "side",
        r"\bck\s*ed\b": "checked",
        r"\bdragline\b": "unit",
        r"\bn\b": "",
    }
    for pat, rep in replacements.items():
        norm = re.sub(pat, rep, norm)
    tokens = []
    for tok in norm.split():
        if tok.isdigit() or len(tok) <= 1:
            continue
        if len(tok) > 4 and tok.endswith("s"):
            tok = tok[:-1]
        tokens.append(tok)
    return set(tokens)


def _compute_near_duplicate_groups(df: pd.DataFrame, jaccard_threshold: float = 0.72) -> List[str]:
    """Assign a group_id per record, clustering near-duplicate texts and shared source groups."""
    if "group_id" in df.columns and df["group_id"].notna().all():
        base_groups = df["group_id"].astype(str).tolist()
    else:
        base_groups = [f"g_{i}" for i in range(len(df))]

    # Also merge any records with high canonical token overlap so paraphrases/templates stay in one split
    token_sets = [_canonical_tokens_for_grouping(t) for t in df["text"].tolist()]
    parent = list(range(len(df)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # Link by explicit base_group first
    by_base: Dict[str, int] = {}
    for idx, bg in enumerate(base_groups):
        if bg in by_base:
            union(idx, by_base[bg])
        else:
            by_base[bg] = idx

    # Fast grouping of exact canonical token-set matches (catches word-order paraphrases)
    by_canon: Dict[Tuple[str, ...], int] = {}
    for idx, tset in enumerate(token_sets):
        if not tset:
            continue
        sig = tuple(sorted(tset))
        if sig in by_canon:
            union(idx, by_canon[sig])
        else:
            by_canon[sig] = idx

    # Inverted-index candidate search for near-duplicate texts
    inv_index: Dict[str, List[int]] = defaultdict(list)
    for idx, tset in enumerate(token_sets):
        if len(tset) < 3:
            continue
        for tok in sorted(tset):
            if len(tok) >= 3:
                inv_index[tok].append(idx)

    checked_pairs = set()
    for idxs in inv_index.values():
        if len(idxs) > 800:
            continue
        for i_pos in range(len(idxs)):
            a = idxs[i_pos]
            ta = token_sets[a]
            for j_pos in range(i_pos + 1, len(idxs)):
                b = idxs[j_pos]
                if find(a) == find(b):
                    continue
                pair = (min(a, b), max(a, b))
                if pair in checked_pairs:
                    continue
                checked_pairs.add(pair)
                tb = token_sets[b]
                if abs(len(ta) - len(tb)) > 3:
                    continue
                inter = len(ta & tb)
                union_len = len(ta | tb)
                if union_len > 0 and (inter / union_len) >= jaccard_threshold:
                    union(a, b)

    return [f"grp_{find(i)}" for i in range(len(df))]


def stratified_group_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = RANDOM_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split dataset into train/val/test with group preservation and multi-label stratification."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("Split ratios must sum to 1.0")

    rng = np.random.default_rng(seed)
    work = df.copy().reset_index(drop=True)
    groups = _compute_near_duplicate_groups(work)
    work["_split_group"] = groups

    # Build extended stratification matrix: 6 defect categories + is_normal + is_unknown
    y_def = np.vstack([encode_defect_labels(v) for v in work["defect_labels"]])
    is_normal = (work["defect_present"] == "No").astype(np.int64).to_numpy()[:, None]
    is_unknown = (work["defect_present"] == "Unknown").astype(np.int64).to_numpy()[:, None]
    strat_matrix = np.hstack([y_def, is_normal, is_unknown])

    # Aggregate counts per group
    group_indices: Dict[str, List[int]] = defaultdict(list)
    for idx, g in enumerate(groups):
        group_indices[g].append(idx)

    group_keys = list(group_indices.keys())
    rng.shuffle(group_keys)

    # Sort groups by rarest label presence and size descending for balanced greedy assignment
    total_counts = strat_matrix.sum(axis=0).astype(np.float64) + 1e-6
    group_vecs = {g: strat_matrix[group_indices[g]].sum(axis=0) for g in group_keys}
    group_sizes = {g: len(group_indices[g]) for g in group_keys}

    def rarity_score(g: str) -> float:
        vec = group_vecs[g]
        return float(np.sum(vec / total_counts))

    group_keys.sort(key=lambda g: (rarity_score(g), group_sizes[g]), reverse=True)

    target_ratios = np.array([train_ratio, val_ratio, test_ratio], dtype=np.float64)
    target_counts = total_counts[None, :] * target_ratios[:, None]  # (3, num_classes)
    target_sizes = len(work) * target_ratios

    current_counts = np.zeros_like(target_counts)
    current_sizes = np.zeros(3, dtype=np.float64)
    split_groups: List[List[str]] = [[], [], []]

    for g in group_keys:
        g_vec = group_vecs[g]
        g_size = group_sizes[g]

        # Score each split by deficit on active labels in this group + overall size deficit
        best_split = 0
        best_score = -1e18
        active = g_vec > 0
        for s_idx in range(3):
            if active.any():
                # Relative remaining capacity across active labels
                rem_ratio = (target_counts[s_idx, active] - current_counts[s_idx, active]) / np.maximum(
                    target_counts[s_idx, active], 1.0
                )
                label_score = float(np.mean(rem_ratio))
            else:
                label_score = 0.0
            size_rem = (target_sizes[s_idx] - current_sizes[s_idx]) / max(target_sizes[s_idx], 1.0)
            score = 0.75 * label_score + 0.25 * size_rem
            if score > best_score:
                best_score = score
                best_split = s_idx

        split_groups[best_split].append(g)
        current_counts[best_split] += g_vec
        current_sizes[best_split] += g_size

    split_dfs = []
    for s_idx in range(3):
        idxs = [i for g in split_groups[s_idx] for i in group_indices[g]]
        sub = work.iloc[sorted(idxs)].drop(columns=["_split_group"]).reset_index(drop=True)
        split_dfs.append(sub)

    return split_dfs[0], split_dfs[1], split_dfs[2]
