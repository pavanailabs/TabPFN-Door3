# Search small, submit big: Autofit on Kaggle S6E12

Advent of TabPFN-4, door 3 ("Impress the Grandmaster"), Track A.

[Playground S6E12, Predicting Employee Attrition](https://www.kaggle.com/competitions/playground-series-s6e12)
has 699,689 training rows, 27 features and a ROC AUC metric. Autofit scores
every experiment with 8-fold cross-validation on the TabPFN API, so a session
on the full table would cost about 160M tokens at its default of 20
experiments. Instead I let Autofit search
on a 100k-row sample, then refit its recipe with all the rows as TabPFN-4
context and checked on a holdout which of the two actually mattered.

**Results**

- Public leaderboard: **0.83726**, rank 374 of 607 (4 Dec 2026), from the
  steered session's recipe with all 699,689 rows as context.
- Context did more than feature engineering. Plain TabPFN-4 gained
  **+0.0020** AUC on the holdout going from 100k to 600k rows of context.
  Autofit's best recipes gained +0.00005 to +0.00022 over plain TabPFN-4 at
  100k.
- Steering helped a little. The steered recipe beat the unsteered one by
  +0.00022 [+0.00003, +0.00040] at 600k context (+0.00012
  [-0.00006, +0.00028] at 100k).
- At 600k context neither recipe is clearly better than plain TabPFN-4.

## What I did

1. Split the training rows once (`src/splits.py`, seed 2026, stratified):
   a 100k **holdout** no session ever sees, a 100k **search** sample with a
   fixed 5-fold `fold` column, and a **pool** of the remaining 499,689 rows.
2. Ran three Autofit sessions on the search sample, all on the same rows and
   folds so their scores compare:
   - **A** (`8cde6d`): unsteered. The context only described the table.
   - **B** (`2c123d`): steered with my notes (below).
   - **C** (`6c6ccd`): started from B's two best scripts, with the public
     dataset S6E12 was generated from attached as a lookup table.
3. Refit the recipes with 100k, 300k and 600k rows of context
   (`src/context.py`, same clone-and-fit Autofit uses for its final model)
   and scored them on the holdout, with paired bootstrap intervals.
4. Submitted B's best recipe refit on all 699,689 rows.

Autofit ran as the Claude Code plugin (sessions, steering) and as a Python
package (`autofit-python`, to load and refit the saved pipelines).

## What I told Autofit, and what changed

Session A got only the table description. Session B got three notes:

1. The data was generated from a public original dataset
   ([Employee Attrition & HR Analytics 2026](https://www.kaggle.com/datasets/uditjain13/employee-attrition-and-hr-analytics-2026),
   CC0, 5,000 rows) that may be used to learn features.
2. Session A found wider tables scored worse (value counts, polynomial
   features, pair target encodings, appended raw columns); prefer compact
   features and filtering.
3. HR hypotheses: overtime x burnout x low manager support; pay below the band
   for role and level; stalled promotion relative to tenure; young, single,
   junior staff leave more.

What changed:

- Note 2 changed how B worked. A mostly added columns and 7 of its 14
  experiments beat the baseline. B replaced columns instead of adding them
  and 9 of 14 did. Its best pipeline is a chain of same-width swaps: pay
  relative to the role x level median, random sign flips off, `department`
  dropped (`job_role` fixes it in all but 2 of 100k rows), education as an
  ordered code, experience before joining instead of total years, and
  career-start age instead of age.
- Of the HR hypotheses, only "pay below the band" helped, and it became the
  base of most later B experiments. The strain column (overtime x burnout /
  support) was the worst run of the session (0.83109), the promotion-stall
  ratio and the young/single/junior flag scored below their base.
- Note 1 did nothing in B: the agent can only read its own working folder, so
  it never opened the file. In C I passed the file as a lookup table. The
  first experiment with it failed and the second (job role replaced by its
  attrition rate in the original data) scored below the run it was built on.

## Results

Autofit sessions, 5-fold CV ROC AUC on the 100k search sample:

| Session | Experiments | Better / not / failed | Baseline | Best single | Final model |
|---|---|---|---|---|---|
| A, unsteered | 15 | 7 / 7 / 0 | 0.83127 | 0.83135 | 0.83141 |
| B, steered | 15 | 9 / 5 / 0 | 0.83127 | 0.83147 | 0.83147 |
| C, original data | 7 | 5 / 0 / 1 | 0.83127 | 0.83149 | 0.83150 |

![sessions](results/figures/sessions.png)

Holdout ROC AUC (100k rows no session saw), with the difference to plain
TabPFN-4 at the same context size (paired bootstrap, 1,000 resamples):

| Model | 100k context | 600k context |
|---|---|---|
| Plain TabPFN-4 | 0.83483 | 0.83683 |
| A best (`univariate_filter`) | 0.83488 (+0.00005 [-0.00010, +0.00020]) | 0.83666 (-0.00016 [-0.00033, +0.00001]) |
| A ensemble (5 members) | 0.83501 (+0.00019 [+0.00007, +0.00031]) | |
| B best (`career_start_age`) | 0.83500 (+0.00017 [+0.00003, +0.00029]) | 0.83688 (+0.00006 [-0.00012, +0.00022]) |
| C best (`onehot_low_card`) | 0.83505 (+0.00022 [+0.00009, +0.00033]) | |

A's recipe at 300k: 0.83647. Full tables: [results/report.md](results/report.md).

![context](results/figures/context.png)

The holdout score at 600k (0.83688) and the public leaderboard at 700k
(0.83726) line up.

## What did not work

- Most of Autofit's ideas on this table. Across all 37 runs (baselines
  included, one failed) the CV scores stay within 0.0005 of the baseline, and
  the agent itself said in sessions A and B that most of the spread is seed
  noise.
- Making the table wider. In A and B, after the first added features (A's
  domain features, B's pay band), every experiment that added columns scored
  lower than the run it built on.
- The original dataset, in every form I tried (see above).
- The submission is below the public median (0.83759). I made one submission
  and did not tune for the leaderboard.
- Two problems in Autofit cost me a session's worth of the original-data idea:
  a file path in the context is silently out of the agent's reach, and a
  lookup table with no `ID` column gets filtered by an implicit join key
  (alphabetically first shared column, here `age`).

## How to run

You need Python 3.12 and [uv](https://docs.astral.sh/uv/), a Kaggle account
that has joined the competition, and a
[TabPFN API key](https://platform.priorlabs.ai/account/api-keys). Put both
tokens in `.env`:

```
TABPFN_TOKEN=...
KAGGLE_API_TOKEN=...
```

Then:

```
make setup     # venv and pinned packages
make data      # Kaggle download, original dataset, fixed splits
make report    # tables and figures from the saved predictions, no TabPFN calls
```

The competition data is not in the repo (Kaggle rules); `make data` downloads
it. Everything in `results/` was produced by the steps below.

To rebuild the submitted model you only need Autofit's Python package. The
Claude Code plugin links its Python at `~/.autofit/bin/autofit-python`, the
Makefile's default; after `uv tool install git+https://github.com/PriorLabs/autofit`
use `make submission AF="$(uv tool dir)/autofit/bin/python"`. `make submission` reruns
`results/autofit/2c123d_B_steered/scripts/015_career_start_age/train.py` with
the seed Autofit gave it (`seed.json` next to it; Autofit keeps seeds out of
`train.py`), refits it on all 699,689 rows and writes
`submissions/2c123d_script_015_career_start_age_699689.csv`. About 2M TabPFN
tokens. Rebuilt this way at 100k context it gives the same holdout predictions
as the saved session (largest difference 0.0).

To redo the Autofit sessions:

1. `make estimate` prints the token cost of the plan (free).
2. Install [Autofit](https://github.com/PriorLabs/autofit) in Claude Code and
   start sessions on `data/search.csv` with target `attrition`, metric ROC AUC,
   the `fold` column, and the contexts in
   `results/autofit/*/report_facts.json`. The agent is not deterministic, so
   new sessions will try different experiments and get new ids.
3. Put your session ids in the `Makefile` and run `make context` (refits from
   the saved sessions and holdout scores; runs already in `results/runs.csv`
   are skipped), then `make collect` to copy the session reports into
   `results/autofit/`.

## Files

```
src/data.py      download competition and original data
src/splits.py    holdout / search (5 folds) / pool
src/quote.py     token cost of the plan, from the API's free quotes
src/context.py   refit a session's model with more context, score or predict
src/collect.py   copy session reports, facts and final-model scripts
src/report.py    tables and figures
results/autofit/ Autofit's report, facts, final-model scripts and seeds
results/runs.csv every holdout and Kaggle run
results/preds/   saved holdout predictions for every run
results/kaggle.csv the leaderboard submission
```

## Cost and hardware

TabPFN-4 on the Prior Labs API, client an Apple M5 Pro laptop (64 GB, macOS
26.7.1). About 11.2M TabPFN tokens in all: roughly 2.2M per 15-experiment
session, 1.0M for session C, 0.09M to 1.0M per holdout run depending on
context, and 2.0M for the Kaggle prediction. Sessions took 4 to 12 minutes,
each 600k-context holdout run about a minute.

## License

Apache-2.0. The original dataset is CC0; the competition data is under
Kaggle's competition rules and is not included.
