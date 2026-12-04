"""Token cost of the planned runs, from the API's free quotes (nothing is run)."""
import os
from pathlib import Path

from dotenv import load_dotenv
from tabpfn_client import set_access_token
from tabpfn_client.api_models import EstimateCostRequest
from tabpfn_client.client import ServiceClient

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
TOKEN = os.environ["TABPFN_TOKEN"]
set_access_token(TOKEN)

N_SEARCH, N_HOLDOUT, N_POOL, N_TEST = 100_000, 100_000, 499_689, 299_867
N_TRAIN = N_SEARCH + N_HOLDOUT + N_POOL


def quote(train, test, cols, n_estimators=4):
    req = EstimateCostRequest.model_validate(dict(
        train_rows=train, test_rows=test, raw_columns=cols, model_version="v4",
        operation="predict", n_estimators=n_estimators))
    return ServiceClient.estimate_cost(req, access_token=TOKEN).estimated_cost


def main(experiments=15, members=4):
    rows = []
    for cols in (27, 40):
        per_exp = 5 * quote(N_SEARCH * 4 // 5, N_SEARCH // 5, cols)
        rows += [
            (f"one experiment, 5 folds, {cols} cols", per_exp),
            (f"session, {experiments} experiments, {cols} cols", per_exp * experiments),
        ]
    for ctx in (100_000, 300_000, N_SEARCH + N_POOL):
        rows.append((f"holdout scored, {ctx:,} context", quote(ctx, N_HOLDOUT, 40)))
    rows.append((f"Kaggle test, ensemble of {members}, 100k context",
                 members * quote(N_SEARCH, N_TEST, 40)))
    rows.append((f"Kaggle test, single pipeline, {N_TRAIN:,} context",
                 quote(N_TRAIN, N_TEST, 40)))
    for name, cost in rows:
        print(f"{name:46s} {cost:>12,}")
    total = (2 * rows[3][1] + sum(c for _, c in rows[4:]))
    print(f"{'plan total (2 sessions at 40 cols + checks)':46s} {total:>12,}")


if __name__ == "__main__":
    main()
