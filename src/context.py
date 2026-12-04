"""Refit a session's final model on more rows and score it on the holdout.

Same as Autofit's own final fit (clone each member, fit, average P(Yes) by
ensemble weight), only with a larger training set. Needs Autofit's Python:

    autofit-python src/context.py --session 8cde6d --dry-run
    autofit-python src/context.py --session 8cde6d --single --contexts 699689 --kaggle

--script rebuilds one pipeline from a committed train.py instead of a saved
session, so the refits work from a clean clone:

    autofit-python src/context.py --session 2c123d \
        --script results/autofit/2c123d_B_steered/scripts/015_career_start_age/train.py
"""
import argparse
import csv
import json
import os
import runpy
import time
from datetime import datetime, timezone
from pathlib import Path

import cloudpickle
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
PREDS = RESULTS / "preds"
SUBMISSIONS = ROOT / "submissions"
SESSIONS = Path.home() / ".autofit" / "sessions"
TARGET = "attrition"
POSITIVE = "Yes"
SEED = 2026
FIELDS = ["session", "model", "context_rows", "eval_set", "eval_rows", "roc_auc",
          "seconds", "finished_at"]


def load_env():
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("TABPFN_TOKEN="):
                os.environ.setdefault("TABPFN_TOKEN", line.split("=", 1)[1].strip())


def final_model(session):
    """Members and weights of the session's final model, from final_model.json."""
    work = SESSIONS / session / "work"
    exp_dir = max(work.glob("experiments_*"), key=lambda p: p.stat().st_mtime)
    info = json.loads((exp_dir / "final_model.json").read_text())
    return exp_dir, info


def members(exp_dir, info, single, experiment=None):
    if experiment:
        return {next(d.name for d in exp_dir.glob(f"*{experiment}") if d.is_dir()): 1.0}
    if single or not info.get("weights"):
        return {info["best"]: 1.0}
    return dict(info["weights"])


class _Captured(Exception):
    pass


def pipeline_from_script(path):
    """The `pipeline` an Autofit train.py builds, without running its evaluate()."""
    import autofit.core

    def capture(pipeline, *args, **kwargs):
        raise _Captured(pipeline)

    real = autofit.core.evaluate
    autofit.core.evaluate = capture
    try:
        runpy.run_path(str(path), run_name="autofit_script")
    except _Captured as c:
        pipeline = c.args[0]
        seed = Path(path).with_name("seed.json")
        if seed.exists():
            pipeline.steps[-1][1].set_params(**json.loads(seed.read_text()))
        return pipeline
    finally:
        autofit.core.evaluate = real
    raise SystemExit(f"{path} never called evaluate()")


def load_pipelines(exp_dir, weights):
    # pipeline.pkl is Autofit's own format and holds code its agent wrote:
    # load only sessions you ran yourself.
    out = {}
    for name in weights:
        with open(exp_dir / name / "pipeline.pkl", "rb") as f:
            out[name] = cloudpickle.load(f)
    return out


def context_rows(n):
    """The first n rows of search + shuffled pool (+ holdout for Kaggle runs)."""
    search = pd.read_parquet(DATA / "search.parquet").drop(columns="fold")
    pool = pd.read_parquet(DATA / "pool.parquet").sample(frac=1.0, random_state=SEED)
    rows = pd.concat([search, pool], ignore_index=True)
    if n > len(rows):
        holdout = pd.read_parquet(DATA / "holdout.parquet")
        rows = pd.concat([rows, holdout], ignore_index=True)
    if n > len(rows):
        raise SystemExit(f"only {len(rows):,} labelled rows, asked for {n:,}")
    return rows.iloc[:n]


def features(df):
    return df.drop(columns=[c for c in ("id", TARGET, "fold") if c in df.columns])


def quote(train_rows, test_rows, cols, n_members):
    from tabpfn_client.api_models import EstimateCostRequest
    from tabpfn_client.client import ServiceClient

    req = EstimateCostRequest.model_validate(dict(
        train_rows=train_rows, test_rows=test_rows, raw_columns=cols,
        model_version="v4", operation="predict", n_estimators=4))
    token = os.environ["TABPFN_TOKEN"]
    return n_members * ServiceClient.estimate_cost(req, access_token=token).estimated_cost


def done_runs():
    path = RESULTS / "runs.csv"
    if not path.exists():
        return set()
    with path.open() as f:
        return {(r["session"], r["model"], int(r["context_rows"]), r["eval_set"])
                for r in csv.DictReader(f)}


def append_run(row):
    path = RESULTS / "runs.csv"
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def predict(pipelines, weights, train, test):
    """Weighted mean of P(Yes) over the members, each refit on `train`."""
    X, y = features(train), train[TARGET]
    total = np.zeros(len(test))
    for name, weight in weights.items():
        fitted = clone(pipelines[name]).fit(X, y)
        proba = fitted.predict_proba(features(test))
        total += weight * proba[:, list(fitted.classes_).index(POSITIVE)]
    return total / sum(weights.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--contexts", type=int, nargs="+", default=[100_000, 300_000, 599_689])
    ap.add_argument("--single", action="store_true", help="best experiment alone")
    ap.add_argument("--experiment", help="one experiment by name, e.g. baseline")
    ap.add_argument("--script", help="a committed train.py instead of the saved session")
    ap.add_argument("--kaggle", action="store_true", help="predict the Kaggle test set")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    load_env()

    if args.script:
        script = Path(args.script)
        model = f"script_{script.parent.name}"
        weights = {model: 1.0}
        pipelines = {model: pipeline_from_script(script)}
    else:
        exp_dir, info = final_model(args.session)
        weights = members(exp_dir, info, args.single, args.experiment)
        pipelines = None
        if args.experiment:
            model = next(iter(weights))
        else:
            model = "single" if len(weights) == 1 else "ensemble"
    if args.kaggle:
        test, eval_set = pd.read_csv(DATA / "raw" / "test.csv"), "kaggle_test"
    else:
        test, eval_set = pd.read_parquet(DATA / "holdout.parquet"), "holdout"
    cols = features(test).shape[1]
    print(f"session {args.session}: {model}, members {weights}")

    done = done_runs()
    for n in args.contexts:
        key = (args.session, model, n, eval_set)
        cost = quote(n, len(test), cols, len(weights))
        if key in done:
            print(f"  {n:>9,} context -> {eval_set}: done, skipping")
            continue
        print(f"  {n:>9,} context -> {eval_set} ({len(test):,} rows): ~{cost:,} tokens")
        if args.dry_run:
            continue
        if pipelines is None:
            pipelines = load_pipelines(exp_dir, weights)
        start = time.time()
        p = predict(pipelines, weights, context_rows(n), test)
        secs = round(time.time() - start, 1)
        PREDS.mkdir(parents=True, exist_ok=True)
        out = pd.DataFrame({"id": test["id"], "p_yes": p})
        out.to_parquet(PREDS / f"{args.session}_{model}_{n}_{eval_set}.parquet", index=False)
        auc = None
        if not args.kaggle:
            auc = roc_auc_score(test[TARGET] == POSITIVE, p)
        else:
            SUBMISSIONS.mkdir(exist_ok=True)
            out.rename(columns={"p_yes": TARGET}).to_csv(
                SUBMISSIONS / f"{args.session}_{model}_{n}.csv", index=False)
        append_run(dict(session=args.session, model=model, context_rows=n,
                        eval_set=eval_set, eval_rows=len(test),
                        roc_auc="" if auc is None else f"{auc:.6f}", seconds=secs,
                        finished_at=datetime.now(timezone.utc).isoformat(timespec="seconds")))
        print(f"    roc_auc {auc if auc is None else round(auc, 5)}  ({secs}s)")


if __name__ == "__main__":
    main()
