import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
PROCESSED = BASE / "data" / "processed"
ART = BASE / "artifacts" / "popularity"
ART.mkdir(parents=True, exist_ok=True)

train_inter = pd.read_parquet(PROCESSED / "train_interactions.parquet")

# popularity score = sum(strength) per (course_session_id, item_id)
pop = (train_inter
       .groupby(["course_session_id","item_id"], as_index=False)["strength"]
       .sum()
       .rename(columns={"strength":"pop_score"}))

pop = pop.sort_values(["course_session_id","pop_score"], ascending=[True, False])

out_path = ART / "pop_table.parquet"
pop.to_parquet(out_path, index=False)

print("Saved:", out_path, "rows=", len(pop))
print("Unique courses:", pop["course_session_id"].nunique())
print("Unique items:", pop["item_id"].nunique())
