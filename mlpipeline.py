import pandas as pd
import json
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

def train_and_predict():
    # 1. Load Data
    print("Loading data...")
    try:
        train_df = pd.read_csv("vehicle_data_historical.csv")
        live_df = pd.read_csv("vehicle_data_live.csv")
    except FileNotFoundError:
        print("Error: Data files not found. Run data_script.py first.")
        return

    # 2. Preprocessing
    # Features to use
    features = ["engine_temperature", "vibration_level", "oil_pressure", "rpm"]
    X_train = train_df[features]
    y_train = train_df["maintenance_required"]
    
    # We'll use the live data for prediction
    X_live = live_df[features]
    # We keep the IDs to map back later
    live_ids = live_df["vehicle_id"]

    # 3. Model Training
    print("Training model...")
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    
    # Optional: Verify on a split of historical data
    # X_t, X_v, y_t, y_v = train_test_split(X_train, y_train, test_size=0.2)
    # clf.fit(X_t, y_t)
    # print(classification_report(y_v, clf.predict(X_v)))
    # Re-train on full historical data for best performance
    clf.fit(X_train, y_train)

    # 4. Prediction & Ranking
    print("Predicting maintenance needs for live fleet...")
    # Get probability of class 1 (Maintenance Required)
    probs = clf.predict_proba(X_live)[:, 1]
    
    # Create a DataFrame with results
    results_df = live_df.copy()
    results_df["maintenance_probability"] = probs
    
    # Sort by probability descending
    ranked_df = results_df.sort_values(by="maintenance_probability", ascending=False)
    
    # Select top 200 vehicles
    top_200 = ranked_df.head(200)
    
    # 5. JSON Output Generation
    print("Generating JSON output...")
    output_list = []
    for _, row in top_200.iterrows():
        vehicle_obj = {
            "vehicle_id": row["vehicle_id"],
            "maintenance_probability": float(row["maintenance_probability"]),
            "sensor_data": {
                "engine_temperature": row["engine_temperature"],
                "vibration_level": row["vibration_level"],
                "oil_pressure": row["oil_pressure"],
                "rpm": row["rpm"]
            },
            "status": "Critical" if row["maintenance_probability"] > 0.8 else "Warning"
        }
        output_list.append(vehicle_obj)
        
    with open("maintenance_priority.json", "w") as f:
        json.dump(output_list, f, indent=4)
        
    print(f"Successfully saved {len(output_list)} vehicles to maintenance_priority.json")

if __name__ == "__main__":
    train_and_predict()
