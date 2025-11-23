from fastapi import FastAPI
from app.schemas import ConnectionData
import joblib
import pandas as pd
import os

MODEL_PATH = "model/ids_model.pkl"
PREPROCESSOR_PATH = "model/preprocessor.pkl"

model = joblib.load(MODEL_PATH)
preprocessor = joblib.load(PREPROCESSOR_PATH)

app = FastAPI(title="AI-Powered Intrusion Detection System")

@app.get("/")
def home():
    return {"message": "NIDS API is running"}

@app.post("/predict")
def predict_connection(data: ConnectionData):
    # Convert input to DataFrame
    df = pd.DataFrame([data.dict()])

    # Apply preprocessing
    transformed = preprocessor.transform(df)

    # Predict
    pred = model.predict(transformed)[0]
    prob = model.predict_proba(transformed)[0][1]

    result = "attack" if pred == 1 else "normal"

    return {
        "result": result,
        "attack_probability": float(prob),
        "threat_score": round(float(prob) * 100, 2)
    }
