# app/config.py
"""Application configuration and paths."""

from pathlib import Path

# Paths
BASE = Path(__file__).resolve().parents[1]
INTERIM = BASE / "data" / "interim"
PROCESSED = BASE / "data" / "processed"
RAW = BASE / "data" / "raw" / "OULAD"

ART = BASE / "artifacts"
ART_POP = ART / "popularity"
ART_ALS = ART / "als"
ART_GRU = ART / "gru4rec"

# Data files
INTER_PATH = INTERIM / "interactions.parquet"
TRAIN_INTER_PATH = PROCESSED / "train_interactions.parquet"

POP_PATH = ART_POP / "pop_table.parquet"
ALS_MODEL_PATH = ART_ALS / "model.pkl"
ALS_MAP_PATH = ART_ALS / "mappings.pkl"

GRU_MODEL_PATH = ART_GRU / "gru4rec_pytorch.pt"
GRU_MAP_PATH = ART_GRU / "mappings.pkl"

COURSES_PATH = RAW / "courses.csv"
ASSESS_PATH = RAW / "assessments.csv"
STU_ASSESS_PATH = RAW / "studentAssessment.csv"

# Model parameters
GRU_MAX_LEN = 100  # must match training
