import joblib
import pandas as pd

model = joblib.load("duplicate_model.pkl")

def predict_duplicate(record):
    df = pd.DataFrame([{
        "name_match": record["name_match"],
        "email_match": record["email_match"],
        "phone_match": record["phone_match"],
        "city_match": record["city_match"]
    }])

    prediction = model.predict(df)[0]

    # Safe probability handling
    if len(model.classes_) == 2:
        prob = model.predict_proba(df)[0][1]
    else:
        prob = 1.0 if prediction == 1 else 0.0

    return {
        "prediction": "Duplicate" if prediction == 1 else "Not Duplicate",
        "duplicate_probability": round(float(prob), 2)
    }
