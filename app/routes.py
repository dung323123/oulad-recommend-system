# app/routes.py
"""API routes and endpoints."""

import random
from typing import Optional

import pandas as pd
from fastapi import Query
from fastapi.responses import HTMLResponse, JSONResponse

from .ui import make_html
from .data_loader import cache
from .utils import meta_for, history_for_user_course
from .recommenders import recommend_popularity, recommend_als, recommend_gru4rec


def register_routes(app):
    """Register all API routes to the FastAPI app."""
    
    @app.get("/", response_class=HTMLResponse)
    def home():
        """Render main UI page."""
        return make_html()

    @app.get("/api/sample")
    def api_sample():
        """Get a random user-course pair for demo."""
        assert cache.interactions is not None
        pairs = cache.interactions[["user_id", "course_session_id"]].drop_duplicates()
        row = pairs.sample(1, random_state=random.randint(0, 10_000)).iloc[0]
        return {
            "user_id": int(row["user_id"]), 
            "course_session_id": str(row["course_session_id"])
        }

    @app.get("/api/recommend")
    def api_recommend(
        user_id: int = Query(...),
        course_session_id: str = Query(...),
        model: str = Query("popularity"),
        k: int = Query(10, ge=1, le=50),
    ):
        """Get recommendations for a user in a specific course.
        
        Args:
            user_id: Student ID
            course_session_id: Course identifier (e.g., "CCC__2014B")
            model: Recommendation model ("popularity", "als", or "gru4rec")
            k: Number of recommendations to return
            
        Returns:
            JSON with recommendations, course info, and user progress
        """
        course = str(course_session_id)

        # Get user history for debugging
        try:
            hist = history_for_user_course(user_id, course)
        except Exception:
            hist = []

        # Get recommendations based on selected model
        if model == "popularity":
            rec_ids = recommend_popularity(user_id, course, k)
        elif model == "als":
            rec_ids = recommend_als(user_id, course, k)
        elif model == "gru4rec":
            if cache.gru_model is None:
                return JSONResponse(
                    {"error": "GRU4Rec artifacts not found or invalid under artifacts/gru4rec/."},
                    status_code=400
                )
            rec_ids = recommend_gru4rec(user_id, course, k)
        else:
            return JSONResponse(
                {"error": "model must be popularity | als | gru4rec"},
                status_code=400
            )

        # Attach metadata to recommendations
        recs = []
        for it in rec_ids:
            it = int(it)
            m = meta_for(course, it)
            display_name = f"{str(m['activity_type']).capitalize()} #{it}"
            recs.append({
                "item_id": it,
                "display_name": display_name,
                "activity_type": m["activity_type"],
                "week": m["week"],
            })

        # Course information
        length = cache.course_len.get(course, None)
        upcoming = cache.assess_by_course.get(course, [])

        # User assessment progress
        submitted_count = 0
        avg_score: Optional[float] = None
        
        if cache.stu_assess_df is not None and cache.assess_df is not None:
            user_sub = cache.stu_assess_df[cache.stu_assess_df["id_student"] == user_id]
            
            if not user_sub.empty:
                # Merge with assessment info
                assess_cols = ["id_assessment", "course_session_id", "assessment_type", "date", "weight"]
                if "score" in cache.assess_df.columns:
                    assess_cols.append("score")
                
                tmp = user_sub.merge(
                    cache.assess_df[assess_cols],
                    on="id_assessment",
                    how="inner"
                )
                tmp = tmp[tmp["course_session_id"] == course]
                submitted_count = int(len(tmp))
                
                if submitted_count > 0 and "score" in user_sub.columns:
                    avg_score = float(tmp["score"].mean()) if "score" in tmp.columns else float(user_sub["score"].mean())
                else:
                    scores = user_sub["score"]
                    if "score" in user_sub.columns and not scores.isna().all():
                        avg_score = float(scores.mean())

        return {
            "user_id": user_id,
            "course_session_id": course,
            "model": model,
            "k": k,
            "history_len": len(hist),
            "course": {
                "course_session_id": course,
                "length_days": length,
                "num_assessments": len(upcoming),
            },
            "user_progress": {
                "submitted_assessments": submitted_count,
                "avg_score": avg_score,
            },
            "upcoming_assessments": upcoming[:5],
            "recommendations": recs,
        }
