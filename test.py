import joblib
import pandas as pd
import numpy as np

model = joblib.load('irrigation_model.pkl')

# Example: Current field conditions (adjust values)
test_data = pd.DataFrame({
    'N': [90], 'P': [42], 'K': [43], 
    'temperature': [20.8], 'humidity': [82.2], 
    'ph': [6.5], 'rainfall': [202.935]
})

prediction = model.predict(test_data)[0]
prob = model.predict_proba(test_data)[0]
print(f"Prediction: {prediction}")
print(f"Irrigate Confidence: {max(prob):.2%}")
