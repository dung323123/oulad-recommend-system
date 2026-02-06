import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
INTERIM = BASE / "data" / "interim"
PROCESSED = BASE / "data" / "processed"
PROCESSED.mkdir(parents=True, exist_ok=True)

IN_PATH = INTERIM / "interactions.parquet"
assert IN_PATH.exists(), f"Missing: {IN_PATH}"

df = pd.read_parquet(IN_PATH)

# sort to ensure temporal order
df = df.sort_values(["user_id", "course_session_id", "timestamp"])

# optional: remove consecutive duplicates (same item repeated back-to-back)
df["prev_item"] = df.groupby(["user_id", "course_session_id"])["item_id"].shift(1)
df = df[df["item_id"] != df["prev_item"]].drop(columns=["prev_item"])

# group into sequences
gcols = ["user_id", "course_session_id"]
seq = (
    df.groupby(gcols)
      .agg(items=("item_id", list), times=("timestamp", list))
      .reset_index()
)

# filter very short sequences (need >= 3 to have train/val/test)
seq["n"] = seq["items"].apply(len)
seq = seq[seq["n"] >= 3].reset_index(drop=True)

train_rows, val_rows, test_rows = [], [], []

for row in seq.itertuples(index=False):
    user_id = int(row.user_id)
    course = row.course_session_id
    items = list(map(int, row.items))

    # leave-one-out split: train prefix, val target, test target
    train_items = items[:-2]
    val_true = items[-2]
    test_true = items[-1]

    val_hist = items[:-2]     # history excludes val target
    test_hist = items[:-1]    # history excludes test target

    train_rows.append((user_id, course, train_items))
    val_rows.append((user_id, course, val_hist, val_true))
    test_rows.append((user_id, course, test_hist, test_true))

train = pd.DataFrame(train_rows, columns=["user_id","course_session_id","history_items"])
val   = pd.DataFrame(val_rows,   columns=["user_id","course_session_id","history_items","target_item"])
test  = pd.DataFrame(test_rows,  columns=["user_id","course_session_id","history_items","target_item"])

(train.to_parquet(PROCESSED / "train_sequences.parquet", index=False))
(val.to_parquet(PROCESSED / "val_next_item.parquet", index=False))
(test.to_parquet(PROCESSED / "test_next_item.parquet", index=False))

print("Saved:")
print(" -", PROCESSED / "train_sequences.parquet", "rows=", len(train))
print(" -", PROCESSED / "val_next_item.parquet", "rows=", len(val))
print(" -", PROCESSED / "test_next_item.parquet", "rows=", len(test))
print("Avg train history length:", train["history_items"].apply(len).mean())
