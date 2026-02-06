# app/recommenders.py
"""Recommendation algorithms."""

from typing import List
import torch

from .data_loader import cache
from .utils import history_for_user_course
from .config import GRU_MAX_LEN


def recommend_popularity(user_id: int, course: str, k: int) -> List[int]:
    """Get top-k items based on global popularity in the course."""
    ranked = cache.course_ranked.get(course, [])
    if not ranked:
        return []
    seen = cache.seen_uc.get((user_id, course), set())
    recs = [it for it in ranked if it not in seen]
    return recs[:k]


def recommend_als(user_id: int, course: str, k: int) -> List[int]:
    """Get top-k items using ALS collaborative filtering."""
    if cache.als_model is None or cache.als_mat is None or cache.als_u2i is None:
        return []
    if user_id not in cache.als_u2i:
        return []

    uid = cache.als_u2i[user_id]
    rec_idx, _ = cache.als_model.recommend(
        userid=uid,
        user_items=cache.als_mat[uid],
        N=k + 200,
        filter_already_liked_items=False
    )

    rec_items = [int(cache.als_item_ids[i]) for i in rec_idx]
    seen = cache.seen_uc.get((user_id, course), set())
    recs = [it for it in rec_items if it not in seen]
    return recs[:k]


@torch.no_grad()
def recommend_gru4rec(user_id: int, course: str, k: int) -> List[int]:
    """Get top-k items using GRU4Rec session-based recommendation."""
    if cache.gru_model is None or cache.gru_item2idx is None or cache.gru_item_ids is None:
        return []

    hist_items = history_for_user_course(user_id, course)
    if len(hist_items) < 2:
        return []

    # Convert history items to model indices
    idxs = []
    for it in hist_items[-GRU_MAX_LEN:]:
        key = str(it)
        if key in cache.gru_item2idx:
            idxs.append(cache.gru_item2idx[key])

    if len(idxs) < 2:
        return []

    # Forward pass
    x = torch.tensor(idxs, dtype=torch.long).unsqueeze(0)
    lengths = torch.tensor([len(idxs)], dtype=torch.long)
    logits = cache.gru_model(x, lengths).squeeze(0)

    # Mask out already seen items
    seen_idx = set(idxs)
    if seen_idx:
        logits[list(seen_idx)] = -1e9

    # Get top candidates
    top = torch.topk(logits, k=min(k + 200, logits.shape[0])).indices.tolist()

    # Filter out history and return items
    hist_set = set(hist_items)
    recs = []
    for j in top:
        raw = cache.gru_item_ids[j]
        try:
            it = int(raw)
        except Exception:
            continue
        if it in hist_set:
            continue
        recs.append(it)
        if len(recs) >= k:
            break

    return recs
