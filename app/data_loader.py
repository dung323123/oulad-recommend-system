# app/data_loader.py
"""Data loading and preprocessing utilities."""

from typing import Dict, List, Tuple, Set, Optional, Any
import pickle

import pandas as pd
import numpy as np
from scipy.sparse import coo_matrix

from .config import (
    INTER_PATH, TRAIN_INTER_PATH, POP_PATH, ALS_MODEL_PATH, ALS_MAP_PATH,
    COURSES_PATH, ASSESS_PATH, STU_ASSESS_PATH, GRU_MODEL_PATH, GRU_MAP_PATH
)
from .models import GRU4Rec
import torch


class DataCache:
    """Centralized cache for all loaded data and models."""
    
    def __init__(self):
        # Interactions
        self.interactions: Optional[pd.DataFrame] = None
        self.course_ranked: Dict[str, List[int]] = {}
        self.seen_uc: Dict[Tuple[int, str], Set[int]] = {}
        self.meta_by_course: Dict[str, pd.DataFrame] = {}
        
        # Course and assessment data
        self.courses_df: Optional[pd.DataFrame] = None
        self.assess_df: Optional[pd.DataFrame] = None
        self.stu_assess_df: Optional[pd.DataFrame] = None
        self.assess_by_course: Dict[str, List[Dict[str, Any]]] = {}
        self.course_len: Dict[str, int] = {}
        
        # ALS model
        self.als_model = None
        self.als_maps = None
        self.als_mat = None
        self.als_u2i: Optional[Dict] = None
        self.als_i2i: Optional[Dict] = None
        self.als_item_ids: Optional[List] = None
        
        # GRU4Rec model
        self.gru_model: Optional[GRU4Rec] = None
        self.gru_item_ids: Optional[List[str]] = None
        self.gru_item2idx: Optional[Dict[str, int]] = None


# Global cache instance
cache = DataCache()


def load_interactions():
    """Load interactions data and build indices."""
    df = pd.read_parquet(INTER_PATH)
    df["user_id"] = df["user_id"].astype(int)
    df["item_id"] = df["item_id"].astype(int)
    df["course_session_id"] = df["course_session_id"].astype(str)
    df["timestamp"] = df["timestamp"].astype(int)

    cache.interactions = df

    # seen items per (user, course)
    cache.seen_uc = (
        df.groupby(["user_id", "course_session_id"])["item_id"]
          .apply(lambda s: set(map(int, s.tolist())))
          .to_dict()
    )

    # metadata per course (item_id -> activity_type/week)
    tmp = df[["course_session_id", "item_id", "activity_type", "week_from", "week_to"]].copy()
    tmp["item_id"] = tmp["item_id"].astype(int)
    tmp = tmp.drop_duplicates(["course_session_id", "item_id"])
    cache.meta_by_course = {c: g.set_index("item_id") for c, g in tmp.groupby("course_session_id")}


def load_popularity():
    """Load popularity-based rankings."""
    pop = pd.read_parquet(POP_PATH)
    pop["item_id"] = pop["item_id"].astype(int)
    pop["course_session_id"] = pop["course_session_id"].astype(str)

    cache.course_ranked = (
        pop.sort_values(["course_session_id", "pop_score"], ascending=[True, False])
           .groupby("course_session_id")["item_id"]
           .apply(lambda s: s.astype(int).tolist())
           .to_dict()
    )


def load_course_and_assessments():
    """Load course metadata and assessment information."""
    # Courses
    courses_df = pd.read_csv(COURSES_PATH)
    courses_df["code_module"] = courses_df["code_module"].astype(str)
    courses_df["code_presentation"] = courses_df["code_presentation"].astype(str)
    courses_df["module_presentation_length"] = pd.to_numeric(
        courses_df["module_presentation_length"], errors="coerce"
    ).fillna(0).astype(int)

    cache.courses_df = courses_df
    cache.course_len = {
        f"{r.code_module}__{r.code_presentation}": int(r.module_presentation_length)
        for r in courses_df.itertuples(index=False)
    }

    # Assessments
    assess_df = pd.read_csv(ASSESS_PATH)
    assess_df["code_module"] = assess_df["code_module"].astype(str)
    assess_df["code_presentation"] = assess_df["code_presentation"].astype(str)
    assess_df["assessment_type"] = assess_df["assessment_type"].astype(str)
    assess_df["date"] = pd.to_numeric(assess_df["date"], errors="coerce")
    assess_df["weight"] = pd.to_numeric(assess_df["weight"], errors="coerce")
    assess_df["id_assessment"] = pd.to_numeric(assess_df["id_assessment"], errors="coerce").fillna(-1).astype(int)
    assess_df["course_session_id"] = assess_df["code_module"] + "__" + assess_df["code_presentation"]

    cache.assess_df = assess_df

    def _as_int_or_none(x):
        try:
            if pd.isna(x):
                return None
            return int(x)
        except Exception:
            return None

    # Build upcoming assessments per course
    cache.assess_by_course = {}
    for c, g in assess_df.groupby("course_session_id"):
        g2 = g.copy()
        g2["date_int"] = g2["date"].apply(_as_int_or_none)
        g2["sort_key"] = g2["date_int"].apply(lambda v: (1_000_000 if v is None else v))
        g2 = g2.sort_values("sort_key")
        recs = []
        for r in g2[["id_assessment", "assessment_type", "date_int", "weight"]].itertuples(index=False):
            d = r.date_int
            if d is None or (isinstance(d, float) and pd.isna(d)):
                d_out = None
            else:
                d_out = int(d)

            w = r.weight
            w_out = None if (w is None or (isinstance(w, float) and pd.isna(w))) else float(w)

            recs.append({
                "id_assessment": int(r.id_assessment),
                "assessment_type": str(r.assessment_type),
                "date": d_out,
                "weight": w_out,
            })

        cache.assess_by_course[c] = recs

    # Student assessments
    stu_assess_df = pd.read_csv(STU_ASSESS_PATH)
    stu_assess_df["id_student"] = pd.to_numeric(stu_assess_df["id_student"], errors="coerce").fillna(-1).astype(int)
    stu_assess_df["id_assessment"] = pd.to_numeric(stu_assess_df["id_assessment"], errors="coerce").fillna(-1).astype(int)
    stu_assess_df["date_submitted"] = pd.to_numeric(stu_assess_df["date_submitted"], errors="coerce")
    stu_assess_df["score"] = pd.to_numeric(stu_assess_df["score"], errors="coerce")

    cache.stu_assess_df = stu_assess_df


def load_als():
    """Load ALS model and build matrices."""
    train_inter = pd.read_parquet(TRAIN_INTER_PATH)
    train_inter["user_id"] = train_inter["user_id"].astype(int)
    train_inter["item_id"] = train_inter["item_id"].astype(int)

    with open(ALS_MODEL_PATH, "rb") as f:
        cache.als_model = pickle.load(f)
    with open(ALS_MAP_PATH, "rb") as f:
        cache.als_maps = pickle.load(f)

    cache.als_u2i = cache.als_maps["u2i"]
    cache.als_i2i = cache.als_maps["i2i"]
    cache.als_item_ids = cache.als_maps["item_ids"]

    rows = train_inter["user_id"].map(cache.als_u2i)
    cols = train_inter["item_id"].map(cache.als_i2i)
    data = train_inter["strength"].astype(float)

    cache.als_mat = coo_matrix(
        (data, (rows, cols)),
        shape=(len(cache.als_maps["user_ids"]), len(cache.als_maps["item_ids"]))
    ).tocsr()


def load_gru4rec():
    """Load GRU4Rec model and item mappings."""
    if not GRU_MODEL_PATH.exists() or not GRU_MAP_PATH.exists():
        cache.gru_model = None
        return

    with open(GRU_MAP_PATH, "rb") as f:
        maps = pickle.load(f)

    if "item_ids" not in maps:
        cache.gru_model = None
        return

    cache.gru_item_ids = list(maps["item_ids"])
    cache.gru_item2idx = {str(it): idx for idx, it in enumerate(cache.gru_item_ids)}

    n_items = len(cache.gru_item_ids)
    model = GRU4Rec(n_items=n_items, emb_dim=128, hidden_dim=128, pad_idx=0, dropout=0.2)
    state = torch.load(GRU_MODEL_PATH, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    cache.gru_model = model


def load_all():
    """Load all data and models at startup."""
    load_interactions()
    load_popularity()
    load_course_and_assessments()
    load_als()
    load_gru4rec()


def validate_required_files():
    """Check if all required data files exist."""
    needed = [
        INTER_PATH, TRAIN_INTER_PATH,
        POP_PATH, ALS_MODEL_PATH, ALS_MAP_PATH,
        COURSES_PATH, ASSESS_PATH, STU_ASSESS_PATH
    ]
    missing = [str(p) for p in needed if not p.exists()]
    if missing:
        raise RuntimeError("Missing required files:\n" + "\n".join(missing))
