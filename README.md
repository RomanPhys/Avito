# Bot detection from cookie event logs

[Русская версия](README.ru.md) (full write-up with per-fold ablations, rejected features, and open questions)

Solution for an Avito challenge on classifying 24-hour cookie activity windows (11,091 train cookies from Apr 6-19, 4,909 test cookies from Apr 20-26, 328,905 events total, 8.1% bots). Everything runs top-to-bottom in [solution.ipynb](solution.ipynb) using `HistGradientBoostingClassifier` and produces [submission.csv](submission.csv). The metric is max precision at recall >= 0.70 (`P@R0.7`).

## Scores

| Feature set | Hidden test | 3 long folds (single model) |
|---|---|---|
| Challenge baseline | 0.099 | - |
| 99 behavioral features | 0.839 | 0.805 |
| + 13 listing-reputation means (112) | - | 0.845 |
| + cumulative LLR (113) | - | 0.854 |

The hidden-test score is only available for the 99-feature version because the leaderboard closed before I built the listing-reputation features. The final notebook also blends the full-data model (0.7) with mean ranks of 24 bootstrap models (0.3); that exact 113-feature blend wasn't evaluated separately on the 3 long folds.

## Main findings

**Behavior inside the window.** Scrapers can easily fake volume, so most of the signal comes from distribution shapes rather than raw counts: inter-event timing and burstiness, peak intensity, corpus-level context, and cursor coordinates. Cursor features are a good example of feature interaction: alone they score only 0.113, yet removing them drops the full behavioral set from 0.760 to 0.670.

**Listing reputation and the second leakage.** Parsers revisit a narrow catalog, so target-encoding `item_id` gives the largest single jump (+0.04 on the 3 long folds). Beyond the obvious leakage of excluding a cookie's own label, there is a subtler train/inference mismatch: test cookies see all 14 labeled days as history (0.62 coverage), whereas past-only training cookies start with an empty pool (0.31 coverage). Using all labeled days except a cookie's own day raises train coverage to 0.56 and gains +0.030 on validation (0.857 vs 0.827), which holds because the signal doesn't decay over 0-6 day lags. Cumulative LLR is the exception: because it sums log-odds across `k` viewed items, any tiny pool mismatch gets multiplied by `k`, so LLR is computed strictly from past days. Both past-only and leave-one-day-out variants are in the code.

**Why a single fold number is fragile.** Changing the smoothing prior `p0` from `0.0810` to `0.081057` shifts features by ~5e-5, yet moved the Apr 13 fold from 0.885 to 0.864. Standard seed checks miss this completely because `HistGradientBoostingClassifier` here has zero `random_state` variance. `P@R0.7` is a step function on cookie ranks: swapping ~9 cookies across the threshold shifts the score by 0.02. Upgrading `scikit-learn` from 1.8.0 to 1.9.1 caused a similar drop (0.820 -> 0.786), which is why [requirements.txt](requirements.txt) pins exact versions with `==`.

## How to run

Put the challenge files under `data/` and keep [metric.py](metric.py) next to the notebook. The notebook is saved with cell outputs; a full rerun takes ~30 minutes.

```bash
pip install -r requirements.txt jupyter
jupyter notebook solution.ipynb
```
