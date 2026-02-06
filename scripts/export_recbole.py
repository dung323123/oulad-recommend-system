import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
INTERIM = BASE / "data" / "interim"
OUT_DIR = BASE / "data" / "recbole" / "oulad_seq"
OUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(INTERIM / "interactions.parquet")

# sort + remove consecutive duplicates exactly like before
df = df.sort_values(["user_id", "course_session_id", "timestamp"])
prev_item = df.groupby(["user_id","course_session_id"])["item_id"].shift(1)
df = df[df["item_id"] != prev_item].copy()

# keep only sequences with length>=3 (same constraint)
g = df.groupby(["user_id","course_session_id"], sort=False)
df["n"] = g["item_id"].transform("size")
df = df[df["n"] >= 3].copy()
df = df.drop(columns=["n"])

# session-user id (treat each user-course as a "user" for sequential training)
df["session_user_id"] = df["user_id"].astype(str) + "__" + df["course_session_id"].astype(str)

# RecBole .inter format
out = df[["session_user_id","item_id","timestamp"]].copy()
out.columns = ["user_id:token", "item_id:token", "timestamp:float"]

out_path = OUT_DIR / "oulad_seq.inter"
out.to_csv(out_path, sep="\t", index=False)
print("Saved:", out_path, "rows=", len(out))
print("Unique session users:", out["user_id:token"].nunique())
print("Unique items:", out["item_id:token"].nunique())
