import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from utils import load_and_clean_dataset

DATA_PATH = "data/KDDTrain+.csv"
MODEL_DIR = "model"
PREPROCESSOR_PATH = os.path.join(MODEL_DIR, "preprocessor.pkl")
MODEL_PATH = os.path.join(MODEL_DIR, "ids_model.pkl")

def train_model():
    print("[+] Loading dataset...")
    df = load_and_clean_dataset(DATA_PATH)

    print("[+] Loading preprocessor...")
    preprocessor = joblib.load(PREPROCESSOR_PATH)

    X = df.drop(columns=["label", "binary_label"])
    y = df["binary_label"]

    print("[+] Transforming features...")
    X_transformed = preprocessor.transform(X)

    print("[+] Splitting dataset...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_transformed, y, test_size=0.2, random_state=42
    )

    print("[+] Training Random Forest model...")
    model = RandomForestClassifier(
        n_estimators=150,
        n_jobs=-1,
        random_state=42
    )

    model.fit(X_train, y_train)

    print("[+] Evaluating model...")
    accuracy = model.score(X_test, y_test)
    print(f"[✓] Model Accuracy: {accuracy * 100:.2f}%")

    print(f"[+] Saving model → {MODEL_PATH}")
    joblib.dump(model, MODEL_PATH)

    print("[✓] Training completed!")

if __name__ == "__main__":
    train_model()
