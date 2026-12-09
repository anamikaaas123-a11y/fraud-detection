# Credit Card Fraud Detection (Imbalanced Learning)

Detects fraudulent transactions in a highly imbalanced dataset (~0.17% fraud)
using cost-sensitive XGBoost, a time-based split, and threshold tuning.

## Dataset
[Credit Card Fraud Detection (Kaggle)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud):
284,807 transactions, 492 frauds. Download `creditcard.csv` and place it in `data/`.
The file is not included in this repo because of its size.

## Approach
- Metrics: PR-AUC (primary), precision, recall, confusion matrix. Accuracy is not used.
- Time-ordered 70/15/15 split into train/validation/test. Scaler fit on train only.
- XGBoost with `scale_pos_weight` to handle the imbalance.
- Threshold chosen on the validation set, evaluated once on the test set.

## Setup
```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
On Mac, XGBoost also needs `brew install libomp`.

## Run
```
python src/train.py --data data/creditcard.csv
```

## Results (test set: 42,722 transactions, 52 frauds)
| Metric | Value |
|--------|-------|
| PR-AUC | 0.764 |
| ROC-AUC | 0.980 |
| Precision (fraud) | 1.00 |
| Recall (fraud) | 0.69 |
| Frauds caught / missed | 36 / 16 |
| False alarms | 0 |

## Notes
- The strict threshold (0.985) gives zero false alarms but misses some fraud.
  Lowering it trades precision for recall.
- With only 52 frauds in the test set, results vary a lot between runs.
- Features V1-V28 are PCA components, so feature engineering is limited on this data.