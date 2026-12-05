import dns.resolver
dns.resolver.default_resolver = dns.resolver.Resolver(configure=False)
dns.resolver.default_resolver.nameservers = ['8.8.8.8', '1.1.1.1']

import os
import joblib
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from dotenv import load_dotenv
from pymongo import MongoClient
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

load_dotenv()
MONGO_URI = os.getenv("MONGO_URI")
client = MongoClient(MONGO_URI)
db = client["smartshelfx"]

def fetch_or_generate_training_data():
    """Pulls real Stock-Out history from MongoDB; augments with synthetic history if < 60 rows."""
    txns = list(db["stocktransactions"].find({"type": "OUT"}))
    products = list(db["products"].find())

    rows = []
    if len(txns) >= 60:
        for t in txns:
            rows.append({
                "sku": str(t.get("productId", "SKU_DEFAULT")),
                "date": pd.to_datetime(t.get("createdAt", datetime.utcnow())),
                "units_sold": float(t.get("quantity", 1))
            })
    else:
        print("⚠️ Fewer than 60 real Stock-Out records found — generating 180 days of baseline training data...")
        np.random.seed(42)
        skus = [p.get("sku", f"SKU-{i}") for i, p in enumerate(products)] or ["ELEC-101", "ELEC-102", "HLTH-501"]
        start_date = datetime.utcnow() - timedelta(days=180)
        for sku in skus:
            base_demand = np.random.randint(3, 18)
            for d in range(180):
                curr_date = start_date + timedelta(days=d)
                weekend_boost = 1.35 if curr_date.weekday() >= 5 else 1.0
                noise = np.random.normal(0, 1.5)
                sold = max(0, round(base_demand * weekend_boost + noise))
                rows.append({"sku": sku, "date": curr_date, "units_sold": sold})

    df = pd.DataFrame(rows)
    df["date"] = df["date"].dt.floor("D")
    daily = df.groupby(["sku", "date"], as_index=False)["units_sold"].sum()
    daily = daily.sort_values(["sku", "date"]).reset_index(drop=True)
    return daily

def engineer_features(df):
    """Creates time-series lag features, rolling windows, and calendar signals."""
    df["day_of_week"] = df["date"].dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["month"] = df["date"].dt.month

    # Lag & rolling demand per SKU
    df["lag_1"] = df.groupby("sku")["units_sold"].shift(1)
    df["lag_3"] = df.groupby("sku")["units_sold"].shift(3)
    df["lag_7"] = df.groupby("sku")["units_sold"].shift(7)
    df["rolling_mean_7"] = df.groupby("sku")["units_sold"].transform(lambda x: x.shift(1).rolling(7, min_periods=1).mean())
    df["rolling_std_7"] = df.groupby("sku")["units_sold"].transform(lambda x: x.shift(1).rolling(7, min_periods=1).std().fillna(0))

    df = df.dropna().reset_index(drop=True)
    features = ["day_of_week", "is_weekend", "month", "lag_1", "lag_3", "lag_7", "rolling_mean_7", "rolling_std_7"]
    return df[features], df["units_sold"]

def train_and_save():
    daily_df = fetch_or_generate_training_data()
    X, y = engineer_features(daily_df)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = XGBRegressor(
        n_estimators=250,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.85,
        random_state=42
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = root_mean_squared_error(y_test, preds)

    joblib.dump(model, "restock_xgb_model.joblib")
    print(f"✅ Model trained & saved to restock_xgb_model.joblib | MAE: {mae:.2f} | RMSE: {rmse:.2f}")

if __name__ == "__main__":
    train_and_save()