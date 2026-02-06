import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
INTERIM = BASE / "data" / "interim"
PROCESSED = BASE / "data" / "processed"
PROCESSED.mkdir(parents=True, exist_ok=True)

IN_PATH = INTERIM / "interactions.parquet"
assert IN_PATH.exists(), f"Missing: {IN_PATH}"

df = pd.read_parquet(IN_PATH)

# 1) sort theo thời gian trong (user, course)
df = df.sort_values(["user_id", "course_session_id", "timestamp"])

# 2) remove consecutive duplicates (giống script split của bạn)
prev_item = df.groupby(["user_id", "course_session_id"])["item_id"].shift(1)
df = df[df["item_id"] != prev_item].copy()

# 3) compute position + group size
g = df.groupby(["user_id", "course_session_id"], sort=False)
df["pos"] = g.cumcount()          # 0..n-1
df["n"] = g["item_id"].transform("size")

# 4) keep groups with n>=3 (mới có train/val/test)
df = df[df["n"] >= 3].copy()

# 5) train = all but last 2 events
train_inter = df[df["pos"] < df["n"] - 2].drop(columns=["pos", "n"])

out_path = PROCESSED / "train_interactions.parquet"
train_inter.to_parquet(out_path, index=False)

print("Saved:", out_path)
print("Rows:", len(train_inter))
print("Unique users:", train_inter["user_id"].nunique())
print("Unique items:", train_inter["item_id"].nunique())
print("Unique (user,course):", train_inter[["user_id","course_session_id"]].drop_duplicates().shape[0])
