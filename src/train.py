"""Credit card fraud detection with imbalanced data."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, classification_report,
                             confusion_matrix, precision_recall_curve,
                             roc_auc_score)
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


def time_split(df, train_frac=0.70, val_frac=0.15):
    df = df.sort_values("Time").reset_index(drop=True)
    n = len(df)
    i, j = int(n * train_frac), int(n * (train_frac + val_frac))
    return df.iloc[:i].copy(), df.iloc[i:j].copy(), df.iloc[j:].copy()


def pick_threshold(y_true, proba, min_precision=None):
    prec, rec, thr = precision_recall_curve(y_true, proba)
    prec, rec = prec[:-1], rec[:-1]
    if min_precision is not None:
        ok = prec >= min_precision
        if ok.any():
            return float(thr[ok][np.argmax(rec[ok])])
    f1 = 2 * prec * rec / (prec + rec + 1e-9)
    return float(thr[np.argmax(f1)])


def main(args):
    df = pd.read_csv(args.data)
    train, val, test = time_split(df)

    scaler = StandardScaler().fit(train[["Amount", "Time"]])
    for part in (train, val, test):
        part[["Amount", "Time"]] = scaler.transform(part[["Amount", "Time"]])

    features = [c for c in df.columns if c != "Class"]
    X_tr, y_tr = train[features], train["Class"]
    X_va, y_va = val[features], val["Class"]
    X_te, y_te = test[features], test["Class"]

    spw = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
    model = XGBClassifier(
        n_estimators=400, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=spw, eval_metric="aucpr",
        random_state=42, n_jobs=-1,
    )
    model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)

    thr = pick_threshold(y_va, model.predict_proba(X_va)[:, 1], args.min_precision)
    proba = model.predict_proba(X_te)[:, 1]
    pred = (proba >= thr).astype(int)

    metrics = {
        "pr_auc": float(average_precision_score(y_te, proba)),
        "roc_auc": float(roc_auc_score(y_te, proba)),
        "threshold": thr,
        "confusion_matrix": confusion_matrix(y_te, pred).tolist(),
    }
    print(json.dumps(metrics, indent=2))
    print(classification_report(y_te, pred, digits=4))

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    joblib.dump({"model": model, "scaler": scaler, "threshold": thr}, out / "model.joblib")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/creditcard.csv")
    p.add_argument("--out", default="artifacts")
    p.add_argument("--min-precision", type=float, default=None)
    main(p.parse_args())