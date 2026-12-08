# Credit Card Fraud Detection — Risk Scoring Project

## What this is
A small, honest fraud-detection project built on the [Kaggle Credit Card Fraud
Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).
Built as a hands-on extension of an analytics engineering background (SQL, dbt,
BigQuery/Snowflake, Power BI) into predictive modeling.

**Goal:** score transactions by fraud risk and produce an output analysts could
plausibly act on — not to claim a production-ready fraud system.

## Dataset
- 284,807 transactions from European cardholders, September 2013, over 2 days.
- 492 are fraud (0.17%) — heavily imbalanced.
- Features `V1`-`V28` are PCA-transformed (anonymized) for confidentiality;
  `Time` and `Amount` are the only untransformed features.
- Zero missing values across all 31 columns.
- Fraud amounts are right-skewed: lower median ($9.25) than legit ($22.00),
  but a higher mean ($122 vs $88) — a mix of small "test" charges and a few
  large fraudulent transactions.
- Features most correlated with fraud: `V17`, `V14`, `V12`, `V10`.

## Approach
1. EDA — class balance, amount/time distributions, correlation check.
2. Baseline model: logistic regression (no imbalance handling).
3. Handled class imbalance via a systematic `class_weight` sweep — tested
   weights from 1 to 577, chose weight=10 over the highest-F1 option to
   favor recall.
4. Stronger model: XGBoost, beat logistic regression on every metric even
   unweighted. Swept `scale_pos_weight` the same way, chose weight=10.
5. Tuned the decision threshold post-training — found the "crossover" point
   isn't actually optimal, ran a finer sweep, chose threshold=0.40 over the
   default 0.50 to catch one additional fraud case.
6. Evaluated on precision, recall, F1 (not accuracy — see below).
7. Exported scored transactions (test set only) for Power BI.
8. Built a one-page Power BI dashboard on the scored output (see Dashboard
   below).

## Why not accuracy
Fraud is 0.17% of transactions. A model that predicts "not fraud" for
everything scores 99.83% accuracy while catching zero fraud. In this project,
a baseline logistic regression scored 99.9% accuracy while missing 36% of
actual fraud cases (recall 0.64) — accuracy alone hid a real, serious
weakness. Precision and recall, which measure different things, are what
actually reveal model quality on imbalanced data.

- **Precision** — of everything flagged as fraud, how much was actually fraud?
- **Recall** — of all actual fraud, how much did the model catch?

## Results

**Final model:** XGBoost with `scale_pos_weight=10`, custom decision threshold
of 0.40 (default is 0.50).

Performance on held-out test data (56,962 transactions, 98 actual fraud
cases — never seen during training):

| Metric | Value |
|---|---|
| Precision | 0.874 |
| Recall | 0.847 |
| F1 | 0.860 |

Confusion matrix: 83 true positives, 12 false positives, 15 false negatives,
56,852 true negatives.

**Why recall over precision:** the goal of this project is catching actual
fraud, not minimizing false alarms. In a real fraud-detection system, a
missed fraud (false negative) typically costs real money and erodes customer
trust, while a false positive just means a legitimate transaction gets
flagged for manual review — an inconvenience, not a loss. `scale_pos_weight`
and the decision threshold were both deliberately tuned to favor recall,
accepting a modest increase in false positives (12 out of 56,962
transactions) in exchange for catching more real fraud cases.

**Why threshold=0.40 over 0.50:** the default 0.50 threshold gave slightly
higher precision (0.891) but recall dropped to 0.837 — one fewer real fraud
case caught. Since the entire point of the project is minimizing missed
fraud, 0.40 was chosen instead, catching one additional true fraud case at
the cost of a small precision decrease.

**Model comparison:**

| Model | Precision | Recall | F1 |
|---|---|---|---|
| Logistic regression (baseline, no weighting) | 0.83 | 0.64 | 0.72 |
| Logistic regression (class_weight, weight=10) | 0.69 | 0.85 | 0.76 |
| XGBoost (baseline, no weighting) | 0.90 | 0.80 | 0.84 |
| XGBoost (scale_pos_weight=10, threshold=0.40) | 0.874 | 0.847 | 0.860 |

## Dashboard

![Fraud risk dashboard](visual/dashboard.png)

A one-page Power BI dashboard built on the model's scored output. It shows how the fraud model performs on the held-out test set (56,962 transactions, 98 of them fraud) and lets you move the flagging threshold to see the precision/recall trade-off.

## What is on the page

- **KPI cards**: Total Transactions, Actual Fraud, Flagged, Precision, Recall and F1. Flagged, Precision, Recall and F1 respond to the threshold slider.
- **Threshold slider** (What-if parameter): 0.10 to 0.90 in steps of 0.05, default 0.40. A transaction is flagged when its fraud probability is at or above the threshold.
- **Confusion matrix**: true positives, false negatives, false positives and true negatives at the chosen threshold, with labelled Actual and Predicted axes.
- **Risk tier table**: transactions, actual fraud and fraud rate for the Low, Medium and High tiers. The tiers are fixed in the exported file (threshold 0.40) and do not move with the slider.
- **Amount distribution**: for each amount bucket, the share of fraud transactions and the share of legitimate transactions that fall in it. Buckets are Under $5, $5-$25, $25-$100, $100-$500 and $500 and over (lower edge included). It splits by actual class, so it does not move with the slider.

## What the threshold slider does

Lowering the threshold flags more transactions: recall tends to rise, precision tends to fall. Raising it does the opposite. On this test set:

| Threshold | Flagged | Precision | Recall | F1 |
|---|---|---|---|---|
| 0.40 (default) | 95 | 87.4% | 84.7% | 86.0% |
| 0.50 | 92 | 89.1% | 83.7% | 86.3% |
| 0.90 | 81 | 92.6% | 76.5% | 83.8% |

At 0.40 the model catches 83 of 98 frauds with 12 false alarms. At 0.90 it catches 75 with 6 false alarms. Which setting is right depends on the relative cost of a missed fraud versus a false alarm, which this dataset cannot tell us.

## What the data shows

- 46.9% of fraud transactions are under $5, compared with 23.7% of legitimate ones. The chart shows the pattern only; it does not establish why.
- At 0.40, all 15 missed frauds sit in the Low risk tier, which holds 56,863 transactions. Low does not mean safe.

## How to open it

Download `visual/Dashboard.pbix` (on GitHub, open the file and use the download button) and open it in Power BI Desktop (free). The file embeds the held-out test rows, so it opens without any other files. The data is the public, anonymized credit card fraud dataset; it contains no personal information.

## How to refresh the data

The dashboard reads `data/output/scored_transactions.csv`, which is generated by the modelling notebook and is not committed to the repository.

1. Re-run `notebooks/02_modeling.ipynb` to regenerate `data/output/scored_transactions.csv`.
2. In Power BI Desktop, open Transform data, then Data source settings, and point the source at the new file location. The saved path is specific to the author's machine, so this step is needed on any other computer.
3. Select Refresh. Check that Total Transactions and Actual Fraud still match the new test set, and that Flagged = TP + FP and TP + FP + FN + TN = Total Transactions.

If the model or its tier cut-offs change, update the note on the tier table ("fixed at 0.40").

## Validation

Dashboard values at thresholds 0.30, 0.40 and 0.50 were checked against the precision and recall values from the notebook's threshold sweep. At 0.40, 0.50 and 0.90 the four confusion-matrix cells were checked to sum to the total transactions.

## Dashboard limitations

- The risk tier table and the amount distribution do not respond to the threshold slider.
- Only 98 fraud cases in the test set, so small changes in counts move the percentages noticeably.
- Precision and recall are reported without any cost model, so no threshold is claimed to be optimal.
- The general limitations below apply to the dashboard as well.

## Limitations (honest, not hedged)
- Trained and evaluated on a single historical dataset (Kaggle's anonymized
  credit card transactions) using PCA-transformed features (`V1`-`V28`)
  whose real-world meaning is unknown — this limits how much domain
  reasoning or feature engineering is possible here.
- The dataset spans only two days from a single region (European
  cardholders, September 2013), so there's no evidence of how the model
  would perform across different time periods, geographies, or evolving
  fraud patterns.
- No time-based validation against concept drift — a production system
  would need ongoing retraining and monitoring.
- This project demonstrates modeling and evaluation methodology, not a
  deployment-ready system.

## How to run
Install dependencies:

    pip install -r requirements.txt

Download `creditcard.csv` from the Kaggle link above and place it in
`data/raw/`. Then launch Jupyter:

    jupyter notebook notebooks/

## Project structure

    data/raw/       untouched source CSV (not tracked in git - see .gitignore)
    data/output/    scored_transactions.csv for Power BI (not tracked in git)
    models/         saved trained model (not tracked in git)
    notebooks/      01_eda.ipynb, 02_modeling.ipynb
    visual/         dashboard.png and Dashboard.pbix
