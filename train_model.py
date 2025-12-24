from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import joblib

from data_cleaning import load_and_clean_data
from feature_engineering import create_features

DATA_PATH = "data/merge_pairs.csv"

def train():
    df = load_and_clean_data(DATA_PATH)
    X, y = create_features(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print(classification_report(y_test, y_pred))

    joblib.dump(model, "duplicate_model.pkl")
    print("Model saved as duplicate_model.pkl")

if __name__ == "__main__":
    train()
