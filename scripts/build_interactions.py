import pandas as pd
import numpy as np
from pathlib import Path

# project root (oulad-rec-system/)
BASE = Path(__file__).resolve().parents[1]

RAW = BASE / "data" / "raw" / "OULAD"
OUT = BASE / "data" / "interim"
OUT.mkdir(parents=True, exist_ok=True)

print("BASE =", BASE)
print("RAW exists =", RAW.exists())
print("OUT =", OUT)

studentVle = pd.read_csv(RAW / "studentVle.csv")
vle        = pd.read_csv(RAW / "vle.csv")

# keep needed cols
studentVle = studentVle[["id_student","id_site","date","sum_click"]].copy()
vle = vle[["id_site","code_module","code_presentation",
           "activity_type","week_from","week_to"]].copy()

# clean
studentVle = studentVle.dropna(subset=["id_student","id_site","date"])
studentVle["date"] = studentVle["date"].astype(int)
studentVle["sum_click"] = pd.to_numeric(studentVle["sum_click"], errors="coerce").fillna(0)

# join
df = studentVle.merge(vle, on="id_site", how="inner")

df["user_id"] = df["id_student"].astype(int)
df["item_id"] = df["id_site"].astype(int)
df["timestamp"] = df["date"].astype(int)
df["strength"] = np.log1p(df["sum_click"].clip(lower=0))

df["course_session_id"] = (
    df["code_module"].astype(str) + "__" + df["code_presentation"].astype(str)
)

cols = [
    "user_id","item_id","timestamp","strength",
    "course_session_id","activity_type","week_from","week_to"
]
df = df[cols].sort_values(["user_id","course_session_id","timestamp"])

out_path = OUT / "interactions.parquet"
df.to_parquet(out_path, index=False)
print("Saved:", out_path, "rows =", len(df))
