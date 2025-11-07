from datasets import load_dataset
import tensorflow as tf
import pandas as pd
import numpy as np

# Load the dataset from Hugging Face
diabetes_dataset = load_dataset("GB2024/diabetes")

# Convert to pandas DataFrame
df = diabetes_dataset['train'].to_pandas()

# Select numerical features and target
numerical_features = ['age', 'hypertension', 'heart_disease', 'bmi', 'HbA1c_level', 'blood_glucose_level']
X = df[numerical_features]
y = df['diabetes']

# Preprocessing with TensorFlow
def preprocess_data(X, y):
    # Convert to TensorFlow tensors
    X = tf.convert_to_tensor(X.values, dtype=tf.float32)
    y = tf.convert_to_tensor(y.values, dtype=tf.float32)

    # Normalize numerical features
    mean, variance = tf.nn.moments(X, axes=[0])
    X = (X - mean) / tf.sqrt(variance)
    
    return X, y, mean, variance  # Return normalization parameters

X, y, train_mean, train_variance = preprocess_data(X, y)

# Save normalization parameters for later use
np.save('normalization_mean.npy', train_mean.numpy())
np.save('normalization_variance.npy', train_variance.numpy())

# Split the data
dataset = tf.data.Dataset.from_tensor_slices((X, y))
dataset = dataset.shuffle(buffer_size=len(X))
train_size = int(0.8 * len(X))
train_dataset = dataset.take(train_size).batch(32)
test_dataset = dataset.skip(train_size).batch(32)

# Build the model
model = tf.keras.Sequential([
    tf.keras.layers.Dense(units=1, activation='sigmoid', input_shape=[X.shape[1]])
])

# Compile the model
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Train the model
model.fit(train_dataset, epochs=10)

# Evaluate the model
loss, accuracy = model.evaluate(test_dataset)
print(f"\nAccuracy: {accuracy}")

model_save_path = "diabetes_model.keras" 
model.save(model_save_path)
print(f"\nModel saved to: {model_save_path}")

