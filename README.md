# Credit Risk Scorecard: predicting loan default

A probability-of-default (PD) model built on 150,000 real borrowers. It answers one question a lender asks every day: **how likely is this person to fall seriously behind on repayments in the next two years, and who should we say yes to?**

I built two kinds of model and compared them: a **WoE scorecard** (the traditional, explainable approach lenders and regulators are comfortable with) and **XGBoost** (a modern machine learning model), with a plain logistic regression as a baseline.

## Results (held-out test set of 30,000 borrowers)

| Model | ROC-AUC | Gini | KS | PR-AUC |
|---|---|---|---|---|
| Logistic regression (baseline) | 0.861 | 0.723 | 0.569 | 0.383 |
| WoE scorecard | 0.858 | 0.716 | 0.565 | 0.377 |
| XGBoost | 0.870 | 0.740 | 0.585 | 0.408 |

XGBoost results vary by about 0.002 between machines. The scorecard and logistic regression results are exactly reproducible.

About 6.7% of borrowers default, so accuracy would be a useless measure (always saying "will repay" is 93% accurate). I judge the models on ranking quality (AUC, Gini, KS) and on PR-AUC, which focuses on the rare defaulters.

**What the scorecard does in business terms.** Ranking borrowers by score and looking at the riskiest 10% of the test set, 35.7% of them defaulted, against 0.6% in the safest 10%.

| Approve the safest... | Score cutoff | Default rate among approved | Share of defaulters avoided |
|---|---|---|---|
| 50% | 591 | 1.0% | 92.6% |
| 70% | 571 | 1.7% | 82.1% |
| 80% | 557 | 2.4% | 71.7% |
| 90% | 539 | 3.5% | 53.4% |
| 100% (approve everyone) | none | 6.7% | 0% |

![ROC](outputs/roc.png)
![Calibration](outputs/calibration.png)

The calibration chart matters as much as the AUC: a lender prices loans on the predicted probability, so a predicted 10% should really mean about 10% of those borrowers default. Both models track the diagonal.

## How it works

1. **Clean the data.** One record had age 0 and was removed. In three "times late" columns, 269 borrowers have the value 96 or 98, which is a data-entry code and not a real count, so I treated them as missing and kept a flag. 19.8% of borrowers have no recorded monthly income, so I added a "missing income" flag instead of hiding the gap. Extreme values (for example a debt ratio of 329,664) are capped at percentiles learned from the training data only.
2. **Split before learning anything.** 80% train, 20% test, stratified so both keep the same default rate. Every cap, median and bin edge is learned on the training data only, so no information leaks from the test set.
3. **Weight of Evidence (WoE) and Information Value (IV).** Each feature is cut into bins, and each bin gets a WoE: the log of how many repaid versus defaulted in that bin. IV summarises how useful a feature is. Utilisation (how much of their available credit someone uses) and past late payments are the strongest signals. `outputs/information_value.csv` has the full table.
4. **Scorecard.** A logistic regression on the WoE values, then converted to points: 600 points at 50:1 good-to-bad odds, and every 20 extra points doubles the odds. `outputs/scorecard_points.csv` lists the points for every bin, so any decision can be explained line by line.
5. **XGBoost.** Gradient-boosted trees, with the number of trees chosen by early stopping on a validation slice of the training data, never the test set.
6. **Evaluate once** on the test set: discrimination, calibration, decile table and approval trade-off.

## Limitations (read these before trusting any number)

- **This predicts default probability only.** A real lender also needs loss given default and exposure at default to estimate actual money lost. This dataset has neither, so I make no claim about profit or expected loss.
- **Random split, not a time split.** The data has no dates, so I could not test how the model holds up as conditions change, which is the biggest real-world risk.
- **Only people who were given credit are in the data.** Applicants who were rejected never appear, so a model like this can be biased towards the kind of borrower previously approved ("reject inference" is not handled here).
- **No fairness testing.** Age is a feature in the model and I did not test for bias. A UK lender would need to consider this carefully.
- **Public competition data from 2011.** It is good for learning and demonstration, not for live decisions.
- **No production monitoring or deployment.** This is an analysis project, not a deployed service.

## Data

"Give Me Some Credit", Kaggle competition dataset: https://www.kaggle.com/c/GiveMeSomeCredit. I do not redistribute it. Download `cs-training.csv` from Kaggle and place it in `data/`.

## Run it

```
pip install -r requirements.txt
python src/credit_risk.py
```

Everything in `outputs/` is regenerated (runs in about 10 seconds). Random seed is fixed at 42.
