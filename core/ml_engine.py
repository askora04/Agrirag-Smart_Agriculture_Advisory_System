import joblib
import os
import pandas as pd

class MLEngine:
    def __init__(self, model_path='models/crop_model.joblib'):
        self.model_path = model_path
        self.model = None
        self._load_model()

    def _load_model(self):
        if os.path.exists(self.model_path):
            self.model = joblib.load(self.model_path)
            print("ML Model loaded successfully.")
        else:
            print(f"Model path {self.model_path} not found.")

    def predict(self, input_data):
        """
        input_data should be a dictionary with keys: 
        N, P, K, temperature, humidity, ph, rainfall
        """
        if self.model is None:
            return "Model Error"
        
        df = pd.DataFrame([input_data])
        # Ensure column order matches training (scripts/train_model.py)
        df = df[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']]
        
        prediction = self.model.predict(df)
        return prediction[0]

if __name__ == "__main__":
    engine = MLEngine()
    test_data = {
        'N': 90, 'P': 42, 'K': 43, 
        'temperature': 20.8, 'humidity': 82, 
        'ph': 6.5, 'rainfall': 202.9
    }
    print(f"Predicted Crop: {engine.predict(test_data)}")
