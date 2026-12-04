"""Fixed splits shared by every run.

holdout: 100k rows, never shown to Autofit; scores the context-size check.
search:  100k rows with a stratified 5-fold `fold` column; both Autofit
         sessions run on this table, so their scores are comparable.
pool:    the remaining rows, used only as extra context.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TARGET = "attrition"
SEED = 2026
N_HOLDOUT = 100_000
N_SEARCH = 100_000
N_FOLDS = 5


def main():
    train = pd.read_csv(DATA / "raw" / "train.csv")
    rest, holdout = train_test_split(
        train, test_size=N_HOLDOUT, stratify=train[TARGET], random_state=SEED
    )
    pool, search = train_test_split(
        rest, test_size=N_SEARCH, stratify=rest[TARGET], random_state=SEED
    )
    search = search.copy()
    search["fold"] = -1
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for k, (_, idx) in enumerate(skf.split(search, search[TARGET])):
        search.iloc[idx, search.columns.get_loc("fold")] = k

    for name, df in [("holdout", holdout), ("search", search), ("pool", pool)]:
        df.sort_values("id").to_parquet(DATA / f"{name}.parquet", index=False)
    # Autofit reads a CSV; `id` is a row number, not a feature.
    search.sort_values("id").drop(columns="id").to_csv(DATA / "search.csv", index=False)

    for name, df in [("holdout", holdout), ("search", search), ("pool", pool)]:
        print(f"{name:8s} {len(df):>7,} rows  {TARGET}=Yes {np.mean(df[TARGET] == 'Yes'):.4f}")
    print(search.groupby("fold")[TARGET].apply(lambda s: round((s == "Yes").mean(), 4)).to_dict())


if __name__ == "__main__":
    main()
