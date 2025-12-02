import pandas as pd
import numpy as np
import random

def generate_vehicle_data(num_vehicles=1000):
    """
    Generates synthetic data for a fleet of vehicles.
    """
    data = []
    
    for i in range(num_vehicles):
        vehicle_id = f"V-{1000 + i}"
        
        # Randomly decide if this vehicle is "healthy" or "unhealthy"
        # Let's say 20% of vehicles have issues
        is_unhealthy = random.random() < 0.2
        
        if is_unhealthy:
            # Generate anomalous data
            engine_temp = np.random.uniform(105, 130) # Overheating
            vibration = np.random.uniform(3.0, 5.0)   # High vibration
            oil_pressure = np.random.uniform(10, 25)  # Low pressure
            rpm = np.random.uniform(3500, 5000)       # High RPM stress
            maintenance_label = 1
        else:
            # Generate normal data
            engine_temp = np.random.uniform(80, 100)
            vibration = np.random.uniform(0.5, 2.0)
            oil_pressure = np.random.uniform(30, 60)
            rpm = np.random.uniform(1500, 3000)
            maintenance_label = 0
            
        # Add some noise/randomness so it's not perfect separation
        # Occasionally a healthy car might have one weird reading, or vice versa
        # But for this demo, we keep it relatively separable for the ML model
        
        data.append({
            "vehicle_id": vehicle_id,
            "engine_temperature": round(engine_temp, 2),
            "vibration_level": round(vibration, 2),
            "oil_pressure": round(oil_pressure, 2),
            "rpm": int(rpm),
            "maintenance_required": maintenance_label
        })
        
    return pd.DataFrame(data)

if __name__ == "__main__":
    # Generate training data (historical)
    print("Generating historical training data...")
    train_df = generate_vehicle_data(num_vehicles=2000)
    train_df.to_csv("vehicle_data_historical.csv", index=False)
    print("Saved to vehicle_data_historical.csv")
    
    # Generate live fleet data (current state)
    print("Generating live fleet data...")
    live_df = generate_vehicle_data(num_vehicles=2000)
    # We drop the label for the live data if we want to simulate 'unknown', 
    # but for validation we might want to keep it or save it separately.
    # For this pipeline, let's save it with labels so we can verify our accuracy,
    # but the ML pipeline should pretend it doesn't know.
    live_df.to_csv("vehicle_data_live.csv", index=False)
    print("Saved to vehicle_data_live.csv")
