import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
import os

# Create directories if they don't exist
os.makedirs('data', exist_ok=True)
os.makedirs('models', exist_ok=True)

def generate_synthetic_data(num_samples=1000):
    """
    Generates synthetic crop data: N, P, K, temperature, humidity, ph, rainfall, label
    """
    crops = {
        'rice': {'N': (80, 100), 'P': (35, 50), 'K': (35, 45), 'temp': (20, 27), 'hum': (80, 90), 'ph': (6.0, 7.0), 'rain': (180, 240)},
        'maize': {'N': (60, 80), 'P': (40, 60), 'K': (15, 25), 'temp': (22, 28), 'hum': (55, 75), 'ph': (5.5, 6.5), 'rain': (60, 110)},
        'chickpea': {'N': (20, 40), 'P': (55, 75), 'K': (75, 85), 'temp': (17, 21), 'hum': (14, 20), 'ph': (7.0, 8.5), 'rain': (60, 95)},
        'kidneybeans': {'N': (20, 40), 'P': (55, 75), 'K': (15, 25), 'temp': (15, 25), 'hum': (18, 25), 'ph': (5.5, 6.0), 'rain': (60, 150)},
        'cotton': {'N': (100, 120), 'P': (40, 55), 'K': (15, 25), 'temp': (22, 26), 'hum': (75, 85), 'ph': (7.0, 8.5), 'rain': (60, 100)},
        'coffee': {'N': (90, 110), 'P': (15, 35), 'K': (25, 40), 'temp': (23, 28), 'hum': (50, 65), 'ph': (6.0, 7.5), 'rain': (140, 190)}
    }
    
    data = []
    for crop, params in crops.items():
        for _ in range(num_samples // len(crops)):
            row = {
                'N': np.random.uniform(*params['N']),
                'P': np.random.uniform(*params['P']),
                'K': np.random.uniform(*params['K']),
                'temperature': np.random.uniform(*params['temp']),
                'humidity': np.random.uniform(*params['hum']),
                'ph': np.random.uniform(*params['ph']),
                'rainfall': np.random.uniform(*params['rain']),
                'label': crop
            }
            data.append(row)
            
    return pd.DataFrame(data)

def train_model():
    print("Generating synthetic data...")
    df = generate_synthetic_data()
    df.to_csv('data/crop_data.csv', index=False)
    
    X = df.drop('label', axis=1)
    y = df['label']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Training Random Forest model...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model Training Complete. Accuracy: {accuracy*100:.2f}%")
    
    # Save model and feature list
    joblib.dump(model, 'models/crop_model.joblib')
    print("Model saved to models/crop_model.joblib")

if __name__ == "__main__":
    train_model()
