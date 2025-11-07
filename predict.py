from datasets import load_dataset
import tensorflow as tf
import pandas as pd
import numpy as np

# Load the saved model
loaded_model = tf.keras.models.load_model("diabetes_model.keras")
numerical_features = ['age', 'hypertension', 'heart_disease', 'bmi', 'HbA1c_level', 'blood_glucose_level']

# Recompute training statistics so we normalize the new input the same way
train_mean = np.load('normalization_mean.npy')
train_variance = np.load('normalization_variance.npy')

# Example data for 10 patients
patients = [
    {'age': 54, 'hypertension': 0, 'heart_disease': 0, 'bmi': 28.7, 'HbA1c_level': 6.5, 'blood_glucose_level': 140},
    {'age': 48, 'hypertension': 1, 'heart_disease': 0, 'bmi': 25.3, 'HbA1c_level': 5.8, 'blood_glucose_level': 120},
    {'age': 65, 'hypertension': 1, 'heart_disease': 1, 'bmi': 32.1, 'HbA1c_level': 7.2, 'blood_glucose_level': 160},
    {'age': 35, 'hypertension': 0, 'heart_disease': 0, 'bmi': 23.4, 'HbA1c_level': 5.2, 'blood_glucose_level': 95},
    {'age': 72, 'hypertension': 1, 'heart_disease': 1, 'bmi': 29.8, 'HbA1c_level': 6.8, 'blood_glucose_level': 150},
    {'age': 41, 'hypertension': 0, 'heart_disease': 0, 'bmi': 26.5, 'HbA1c_level': 5.5, 'blood_glucose_level': 110},
    {'age': 58, 'hypertension': 1, 'heart_disease': 0, 'bmi': 31.2, 'HbA1c_level': 6.9, 'blood_glucose_level': 145},
    {'age': 45, 'hypertension': 0, 'heart_disease': 0, 'bmi': 24.8, 'HbA1c_level': 5.6, 'blood_glucose_level': 105},
    {'age': 62, 'hypertension': 1, 'heart_disease': 1, 'bmi': 33.5, 'HbA1c_level': 7.5, 'blood_glucose_level': 170},
    {'age': 39, 'hypertension': 0, 'heart_disease': 0, 'bmi': 22.9, 'HbA1c_level': 5.1, 'blood_glucose_level': 98}
]

eps = 1e-8

# Build input array for all patients
patients_arr = np.array([[patient[f] for f in numerical_features] for patient in patients], dtype=np.float32)

# Normalize using training stats
patients_norm = (patients_arr - train_mean) / np.sqrt(train_variance + eps)

# Convert to tensor and predict
patients_tensor = tf.convert_to_tensor(patients_norm, dtype=tf.float32)
probabilities = loaded_model.predict(patients_tensor)
predicted_classes = (probabilities >= 0.5).astype(int)

# Print results for each patient
print("\nPrediction Results:")
print("-" * 50)
for i, (prob, pred_class) in enumerate(zip(probabilities, predicted_classes), 1):
    print(f"\nPatient {i}:")
    print(f"Predicted probability of diabetes: {float(prob[0]):.4f}")
    print(f"Predicted class: {int(pred_class[0])} ({'diabetes' if pred_class[0]==1 else 'no diabetes'})")
