# Results

## Autofit sessions (5-fold CV on the 100k search sample)

| Session | What Autofit was told | Experiments | Better / not / failed | Baseline | Best single | Final model |
|---|---|---|---|---|---|---|
| A `8cde6d` | unsteered | 15 | 7 / 7 / 0 | 0.83127 | univariate_filter 0.83135 (+0.0001 (0.01% better)) | 0.83141 (+0.0001 (0.02% better)) |
| B `2c123d` | steered: original data note, earlier lessons, HR hypotheses | 15 | 9 / 5 / 0 | 0.83127 | career_start_age 0.83147 (+0.0002 (0.02% better)) | 0.83147 (+0.0002 (0.02% better)) |
| C `6c6ccd` | B's two best scripts + original data as a lookup table | 7 | 5 / 0 / 1 | 0.83127 | onehot_low_card 0.83149 (+0.0002 (0.03% better)) | 0.83150 (+0.0002 (0.03% better)) |

![sessions](figures/sessions.png)

## Holdout (100k rows no session saw)

| Model | Context rows | Holdout ROC AUC | vs plain TabPFN-4, same context [95% CI] |
|---|---|---|---|
| Plain TabPFN-4 | 100,000 | 0.83483 |  |
| A best (009 univariate_filter) | 100,000 | 0.83488 | +0.00005 [-0.00010, +0.00020] |
| B best (015 career_start_age) | 100,000 | 0.83500 | +0.00017 [+0.00003, +0.00029] |
| B best, rebuilt from train.py | 100,000 | 0.83500 | +0.00017 [+0.00003, +0.00029] |
| A ensemble (5 members) | 100,000 | 0.83501 | +0.00019 [+0.00007, +0.00031] |
| C best (007 onehot_low_card) | 100,000 | 0.83505 | +0.00022 [+0.00009, +0.00033] |
| A best (009 univariate_filter) | 300,000 | 0.83647 |  |
| A best (009 univariate_filter) | 599,689 | 0.83666 | -0.00016 [-0.00033, +0.00001] |
| Plain TabPFN-4 | 599,689 | 0.83683 |  |
| B best (015 career_start_age) | 599,689 | 0.83688 | +0.00006 [-0.00012, +0.00022] |

Paired bootstrap, 1000 resamples of the holdout rows.

| Comparison | Δ ROC AUC [95% CI] |
|---|---|
| Plain TabPFN-4, 600k vs 100k context | +0.00200 [+0.00159, +0.00242] |
| A best, 600k vs 100k context | +0.00179 [+0.00140, +0.00215] |
| A best, 600k vs 300k context | +0.00019 [-0.00003, +0.00041] |
| B best vs A best, 100k context | +0.00012 [-0.00006, +0.00028] |
| B best vs A best, 600k context | +0.00022 [+0.00003, +0.00040] |

![context](figures/context.png)

## Kaggle public leaderboard

|   submission_ref | submitted_at_utc    | model                                |   context_rows |   public_roc_auc |   public_rank |   teams | leaderboard_read_at_utc   |
|-----------------:|:--------------------|:-------------------------------------|---------------:|-----------------:|--------------:|--------:|:--------------------------|
|         59337944 | 2026-12-04 07:30:45 | 2c123d 015_career_start_age (single) |         699689 |          0.83726 |           374 |     607 | 2026-12-04 07:31:31       |
