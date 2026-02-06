import pandas as pd
import numpy as np
from pathlib import Path
from scipy.sparse import coo_matrix
from implicit.als import AlternatingLeastSquares
import pickle

BASE = Path(__file__).resolve().parents[1]
PROCESSED = BASE / "data" / "processed"
ART = BASE / "artifacts" / "als"
ART.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(PROCESSED / "train_interactions.parquet")

# stable mappings
user_ids = np.sort(df["user_id"].unique())
item_ids = np.sort(df["item_id"].unique())
u2i = {u:i for i,u in enumerate(user_ids)}
i2i = {it:j for j,it in enumerate(item_ids)}

rows = df["user_id"].map(u2i).astype(int)
cols = df["item_id"].map(i2i).astype(int)
data = df["strength"].astype(float)

mat = coo_matrix((data, (rows, cols)),
                 shape=(len(user_ids), len(item_ids))).tocsr()

model = AlternatingLeastSquares(
    factors=64,
    regularization=0.01,
    iterations=20,
    random_state=42
)
model.fit(mat)

with open(ART / "model.pkl", "wb") as f:
    pickle.dump(model, f)
with open(ART / "mappings.pkl", "wb") as f:
    pickle.dump({"u2i":u2i, "i2i":i2i, "user_ids":user_ids, "item_ids":item_ids}, f)

print("ALS trained on TRAIN ONLY")
print("Users:", len(user_ids), "Items:", len(item_ids))
