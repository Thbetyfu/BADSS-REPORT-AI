
import os, pathlib, json
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

RAW_PATH = pathlib.Path("../data/raw/fer2013.csv")
ART_DIR = pathlib.Path("../artifacts")
ART_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
SPLIT = (0.8, 0.1, 0.1)  # train/val/test

def load_fer(path: pathlib.Path):
    if not path.exists():
        print(f"[WARN] {path} not found. Place fer2013.csv there.")
        return None
    df = pd.read_csv(path)
    return df

def stratified_splits(y, train_ratio, val_ratio, test_ratio, seed=42):
    y = np.array(y)
    X = np.arange(len(y))
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=(1-train_ratio), random_state=seed, stratify=y
    )
    val_size = val_ratio/(val_ratio+test_ratio)
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=1-val_size, random_state=seed, stratify=y_tmp
    )
    return X_train, X_val, X_test

def dist_table(labels, name):
    c = Counter(labels)
    total = sum(c.values())
    rows = []
    for k in sorted(c.keys()):
        n = int(c[k])
        pct = round((n/total*100), 2) if total else 0.0
        rows.append({"split": name, "class": int(k), "count": n, "percent": pct})
    return rows

def class_weights(labels):
    c = Counter(labels)
    total = sum(c.values())
    w = {}
    for k,n in c.items():
        w[int(k)] = round(total / (len(c)*n), 6)
    return w

def main():
    df = load_fer(RAW_PATH)
    if df is None:
        pd.DataFrame(columns=["split","class","count","percent"]).to_csv(ART_DIR/"class_distribution.csv", index=False)
        json.dump({}, open(ART_DIR/"class_weights.json","w"))
        print("[INFO] Place fer2013.csv then rerun.")
        return

    if 'emotion' not in df.columns:
        raise ValueError("Expected column 'emotion' not found in fer2013.csv")
    labels = df['emotion'].values

    X_train, X_val, X_test = stratified_splits(labels, *SPLIT, seed=SEED)
    preview = { "seed": SEED, "split": SPLIT,
                "indices": { "train": list(map(int, X_train[:10])),
                             "val": list(map(int, X_val[:10])),
                             "test": list(map(int, X_test[:10])) } }
    json.dump(preview, open(ART_DIR/"split_preview.json","w"), indent=2)

    rows = []
    rows += dist_table(labels[X_train], "train")
    rows += dist_table(labels[X_val], "val")
    rows += dist_table(labels[X_test], "test")
    pd.DataFrame(rows).to_csv(ART_DIR/"class_distribution.csv", index=False)

    weights = class_weights(labels[X_train])
    json.dump({"seed": SEED, "weights": weights}, open(ART_DIR/"class_weights.json","w"), indent=2)
    
    # Also save class weights as CSV
    weight_rows = [{"class": k, "weight": v} for k, v in weights.items()]
    pd.DataFrame(weight_rows).to_csv(ART_DIR/"class_weights.csv", index=False)

    print("[OK] Saved: artifacts/class_distribution.csv, artifacts/class_weights.json, artifacts/class_weights.csv, artifacts/split_preview.json")

if __name__ == "__main__":
    main()
