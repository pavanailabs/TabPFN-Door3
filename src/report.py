"""Tables and figures from saved predictions and session facts. No API calls.

Writes results/report.md and results/figures/*.png. Needs data/holdout.parquet
(make data) for the labels.
"""
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGS = RESULTS / "figures"
N_BOOT = 1000

SESSIONS = {
    "8cde6d": ("A", "unsteered"),
    "2c123d": ("B", "steered: original data note, earlier lessons, HR hypotheses"),
    "6c6ccd": ("C", "B's two best scripts + original data as a lookup table"),
}
MODELS = {
    ("8cde6d", "001_baseline"): "Plain TabPFN-4",
    ("8cde6d", "single"): "A best (009 univariate_filter)",
    ("8cde6d", "ensemble"): "A ensemble (5 members)",
    ("2c123d", "single"): "B best (015 career_start_age)",
    ("2c123d", "script_015_career_start_age"): "B best, rebuilt from train.py",
    ("6c6ccd", "single"): "C best (007 onehot_low_card)",
}


def load_holdout():
    labels = pd.read_parquet(ROOT / "data" / "holdout.parquet")[["id", "attrition"]]
    y = (labels["attrition"] == "Yes").to_numpy()
    runs = pd.read_csv(RESULTS / "runs.csv")
    runs = runs[runs["eval_set"] == "holdout"].copy()
    preds = {}
    for r in runs.itertuples():
        p = pd.read_parquet(RESULTS / "preds" / f"{r.session}_{r.model}_{r.context_rows}_holdout.parquet")
        assert (p["id"].to_numpy() == labels["id"].to_numpy()).all()
        preds[(r.session, r.model, r.context_rows)] = p["p_yes"].to_numpy()
    return y, runs, preds


def paired_bootstrap(y, a, b, idx):
    diffs = [roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]) for i in idx]
    return roc_auc_score(y, a) - roc_auc_score(y, b), np.percentile(diffs, [2.5, 97.5])


def fmt_diff(d, ci):
    return f"{d:+.5f} [{ci[0]:+.5f}, {ci[1]:+.5f}]"


def sessions_table():
    rows, facts = [], {}
    for sid, (label, notes) in SESSIONS.items():
        f = json.loads(next((RESULTS / "autofit").glob(f"{sid}_*/report_facts.json")).read_text())
        facts[sid] = f
        c = f["counts"]
        rows.append(
            f"| {label} `{sid}` | {notes} | {c['experiments']} | {c['better']} / {c['not_better']}"
            f" / {c['failed']} | {f['baseline']['score']:.5f} | {f['best']['name']} {f['best']['score']:.5f}"
            f" ({f['best']['change_text']}) | {f['final']['score']:.5f} ({f['final']['change_text']}) |")
    head = ("| Session | What Autofit was told | Experiments | Better / not / failed | Baseline |"
            " Best single | Final model |\n|---|---|---|---|---|---|---|")
    return head + "\n" + "\n".join(rows), facts


def holdout_tables(y, runs, preds):
    rng = np.random.default_rng(0)
    idx = [rng.integers(0, len(y), len(y)) for _ in range(N_BOOT)]
    plain = {n: preds[("8cde6d", "001_baseline", n)] for n in (100_000, 599_689)}

    lines = ["| Model | Context rows | Holdout ROC AUC | vs plain TabPFN-4, same context [95% CI] |",
             "|---|---|---|---|"]
    for r in runs.sort_values(["context_rows", "roc_auc"]).itertuples():
        p = preds[(r.session, r.model, r.context_rows)]
        vs = ""
        if r.context_rows in plain and r.model != "001_baseline":
            vs = fmt_diff(*paired_bootstrap(y, p, plain[r.context_rows], idx))
        lines.append(f"| {MODELS[(r.session, r.model)]} | {r.context_rows:,} | {r.roc_auc:.5f} | {vs} |")

    pairs = [
        ("Plain TabPFN-4, 600k vs 100k context", ("8cde6d", "001_baseline", 599_689),
         ("8cde6d", "001_baseline", 100_000)),
        ("A best, 600k vs 100k context", ("8cde6d", "single", 599_689), ("8cde6d", "single", 100_000)),
        ("A best, 600k vs 300k context", ("8cde6d", "single", 599_689), ("8cde6d", "single", 300_000)),
        ("B best vs A best, 100k context", ("2c123d", "single", 100_000), ("8cde6d", "single", 100_000)),
        ("B best vs A best, 600k context", ("2c123d", "single", 599_689), ("8cde6d", "single", 599_689)),
    ]
    comp = ["| Comparison | Δ ROC AUC [95% CI] |", "|---|---|"]
    for name, a, b in pairs:
        comp.append(f"| {name} | {fmt_diff(*paired_bootstrap(y, preds[a], preds[b], idx))} |")
    return "\n".join(lines), "\n".join(comp)


def context_figure(runs):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for (sid, model), label in MODELS.items():
        r = runs[(runs["session"] == sid) & (runs["model"] == model)].sort_values("context_rows")
        if len(r) > 1:
            ax.plot(r["context_rows"] / 1000, r["roc_auc"], marker="o", label=label)
    ax.set_xlabel("Training rows given to TabPFN-4 as context (thousands)")
    ax.set_ylabel("ROC AUC on 100k holdout")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "context.png", dpi=150)
    plt.close(fig)


def sessions_figure(facts):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for sid, (label, _) in SESSIONS.items():
        exps = [e for e in facts[sid]["experiments"] if e["score"] is not None]
        ax.plot([e["number"] for e in exps], [e["score"] for e in exps], marker="o",
                label=f"{label} ({sid})")
    ax.axhline(facts["8cde6d"]["baseline"]["score"], color="grey", ls="--", lw=1,
               label="Plain TabPFN-4 baseline")
    ax.set_xlabel("Experiment number")
    ax.set_ylabel("5-fold CV ROC AUC (100k sample)")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "sessions.png", dpi=150)
    plt.close(fig)


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    y, runs, preds = load_holdout()
    sessions_md, facts = sessions_table()
    holdout_md, comp_md = holdout_tables(y, runs, preds)
    kaggle = pd.read_csv(RESULTS / "kaggle.csv")
    kaggle_md = kaggle.to_markdown(index=False)
    context_figure(runs)
    sessions_figure(facts)

    report = f"""# Results

## Autofit sessions (5-fold CV on the 100k search sample)

{sessions_md}

![sessions](figures/sessions.png)

## Holdout (100k rows no session saw)

{holdout_md}

Paired bootstrap, {N_BOOT} resamples of the holdout rows.

{comp_md}

![context](figures/context.png)

## Kaggle public leaderboard

{kaggle_md}
"""
    (RESULTS / "report.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
