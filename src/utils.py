import pandas as pd

CATEGORICAL_COLS = ["protocol_type", "service", "flag"]

def load_and_clean_dataset(path):
    df = pd.read_csv(path)

    # Convert labels into binary
    df["binary_label"] = df["label"].apply(lambda x: 0 if x == "normal" else 1)

    # Convert non-categorical columns to numeric
    for col in df.columns:
        if col not in CATEGORICAL_COLS and col not in ["label"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Fill NaN
    df = df.fillna(0)

    return df
