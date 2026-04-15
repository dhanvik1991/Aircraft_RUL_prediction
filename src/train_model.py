import pandas as pd
import numpy as numpy
import os
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

train_path = os.path.abspath(os.path.join(BASE_DIR, "../data/train_FD001_processed.csv"))
model_path = os.path.abspath(os.path.join(BASE_DIR, "../models/random_forest.pkl"))


# 🔹 NASA scoring function
def nasa_score(y_true, y_pred):
    score = 0
    for i in range(len(y_true)):
        d = y_pred[i] - y_true[i]
        if d < 0:
            score += numpy.exp(-d / 10) - 1
        else:
            score += numpy.exp(d / 13) - 1
    return score


if __name__ == "__main__":
    print("🔄 Loading processed data...")

    df = pd.read_csv(train_path)
    print(f"✅ Data shape: {df.shape}")

    # 🔹 Feature selection
    features = [col for col in df.columns if 'sensor' in col or 'op_setting' in col]

    X = df[features]
    y = df['RUL']

    print("⚙️ Training Random Forest model...")

    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=15,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X, y)

    print("📊 Evaluating model (on training data for now)...")

    y_pred = model.predict(X)

    rmse = numpy.sqrt(mean_squared_error(y, y_pred))
    score = nasa_score(y.values, y_pred)

    print(f"✅ RMSE: {rmse:.2f}")
    print(f"🔥 NASA Score: {score:.2f}")

    print("💾 Saving model...")
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(model, model_path)

    print("✅ Model training completed!")