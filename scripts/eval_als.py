import pandas as pd
import numpy as np
from pathlib import Path
import pickle, math
from scipy.sparse import coo_matrix

BASE = Path(__file__).resolve().parents[1]
PROCESSED = BASE / "data" / "processed"
ART = BASE / "artifacts" / "als"

K_LIST = [5, 10, 20]

test = pd.read_parquet(PROCESSED / "test_next_item.parquet")
train_inter = pd.read_parquet(PROCESSED / "train_interactions.parquet")

with open(ART / "model.pkl","rb") as f:
    model = pickle.load(f)
with open(ART / "mappings.pkl","rb") as f:
    maps = pickle.load(f)

u2i = maps["u2i"]
i2i = maps["i2i"]
user_ids = maps["user_ids"]
item_ids = maps["item_ids"]

rows = train_inter["user_id"].map(u2i)
cols = train_inter["item_id"].map(i2i)
data = train_inter["strength"].astype(float)

mat = coo_matrix((data, (rows, cols)),
                 shape=(len(user_ids), len(item_ids))).tocsr()

def ndcg_at_rank(rank_1based: int) -> float:
    return 1.0 / math.log2(rank_1based + 1)

metrics = {k: {"hit": 0, "ndcg": 0} for k in K_LIST}
n_eval = 0

for r in test.itertuples(index=False):
    user = int(r.user_id)
    gt = int(r.target_item)
    history = set(map(int, r.history_items))

    if user not in u2i or gt not in i2i:
        continue

    uid = u2i[user]

    recs, _ = model.recommend(
        userid=uid,
        user_items=mat[uid],
        N=max(K_LIST) + 200,
        filter_already_liked_items=False
    )

    rec_items = [int(item_ids[i]) for i in recs]
    candidates = [i for i in rec_items if (i not in history) or (i == gt)]
    if not candidates:
        continue

    n_eval += 1
    for k in K_LIST:
        topk = candidates[:k]
        if gt in topk:
            metrics[k]["hit"] += 1
            metrics[k]["ndcg"] += ndcg_at_rank(topk.index(gt) + 1)

print("Evaluated:", n_eval)
for k in K_LIST:
    print(f"K={k} | HitRate={metrics[k]['hit']/n_eval:.4f} NDCG={metrics[k]['ndcg']/n_eval:.4f}")
