import pandas as pd
import numpy as np
import os
import joblib
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from utils import load_and_clean_dataset

DATA_PATH = "data/KDDTrain+.csv"
MODEL_DIR = "model"
PREPROCESSOR_PATH = os.path.join(MODEL_DIR, "preprocessor.pkl")

CATEGORICAL_COLS = ["protocol_type", "service", "flag"]

def load_dataset():
    df = load_and_clean_dataset(DATA_PATH)

    # convert label → binary
    df["binary_label"] = df["label"].apply(lambda x: 0 if x == "normal" else 1)

    # convert all NON-categorical columns to numeric
    for col in df.columns:
        if col not in CATEGORICAL_COLS and col not in ["label"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # fill NaN that appeared due to conversion
    df = df.fillna(0)

    return df

def create_preprocessor(df):
    # numeric columns = everything except categorical + label
    numeric_features = [
        col for col in df.columns 
        if col not in CATEGORICAL_COLS and col not in ["label", "binary_label"]
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
            ("num", StandardScaler(), numeric_features)
        ]
    )

    return preprocessor

def preprocess_and_save():
    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)

    print("[+] Loading dataset...")
    df = load_dataset()

    print("[+] Creating preprocessing pipeline...")
    preprocessor = create_preprocessor(df)

    X = df.drop(columns=["label", "binary_label"])

    print("[+] Fitting preprocessor...")
    preprocessor.fit(X)

    print(f"[+] Saving preprocessor → {PREPROCESSOR_PATH}")
    joblib.dump(preprocessor, PREPROCESSOR_PATH)

    print("[✓] Preprocessing completed!")

if __name__ == "__main__":
    preprocess_and_save()
