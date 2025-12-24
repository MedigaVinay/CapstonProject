from fastapi import FastAPI
from src.predict import predict_duplicate

app = FastAPI(title="Duplicate Record Detection API")

@app.post("/predict")
def predict(record: dict):
    """
    Input: Matching features
    Output: Duplicate prediction with probability
    """
    return predict_duplicate(record)
