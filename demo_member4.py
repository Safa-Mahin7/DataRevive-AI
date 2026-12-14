"""Standalone demo using fictional metadata, no real records."""
import json
from ai_recommendation import understand_dataset, recommend_datasets

metadata = dict(columns=["tenure", "monthly_charges", "churn"],
                dtypes={"tenure":"int64", "monthly_charges":"float64", "churn":"object"},
                rows=200, column_count=3, purpose="Telecom customer churn", target_column="churn")
print(json.dumps(understand_dataset(metadata), indent=2))
print(json.dumps(recommend_datasets(metadata, ["Insufficient labelled samples"]), indent=2))
