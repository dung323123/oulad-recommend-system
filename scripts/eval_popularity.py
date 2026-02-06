import pandas as pd
import math
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
PROCESSED = BASE / "data" / "processed"
ART = BASE / "artifacts" / "popularity"

K_LIST = [5, 10, 20]

test = pd.read_parquet(PROCESSED / "test_next_item.parquet")
pop = pd.read_parquet(ART / "pop_table.parquet")

# per course -> ranked list
course_ranked = (pop.groupby("course_session_id")["item_id"].apply(list).to_dict())

def ndcg_at_rank(rank_1based: int) -> float:
    return 1.0 / math.log2(rank_1based + 1)

metrics = {k: {"hit": 0, "ndcg": 0} for k in K_LIST}
n_eval = 0

for row in test.itertuples(index=False):
    course = row.course_session_id
    gt = int(row.target_item)
    history = set(map(int, row.history_items))

    ranked = course_ranked.get(course, [])
    if not ranked:
        continue

    candidates = [i for i in ranked if (i not in history) or (i == gt)]
    if not candidates:
        continue

    n_eval += 1
    for k in K_LIST:
        topk = candidates[:k]
        if gt in topk:
            metrics[k]["hit"] += 1
            metrics[k]["ndcg"] += ndcg_at_rank(topk.index(gt) + 1)

print("Evaluated cases:", n_eval)
for k in K_LIST:
    print(f"K={k} | HitRate={metrics[k]['hit']/n_eval:.4f} NDCG={metrics[k]['ndcg']/n_eval:.4f}")
