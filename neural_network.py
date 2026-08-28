# Import necessary libraries
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam

# Step 1: Load the Breast Cancer Dataset
# Replace 'breast_cancer.csv' with the path to your dataset file
data = pd.read_csv('breast_cancer.csv')

# Step 2: Inspect the dataset
print("First five rows of the dataset:")
print(data.head())

# Check the column names
print("\nColumn names in the dataset:")
print(data.columns)

# Check for missing values
print("\nMissing values in the dataset:")
print(data.isnull().sum())

# Step 3: Preprocess the dataset
# Identify the target column name (class labels)
# Adjust this based on your dataset: 'diagnosis', 'target', or another column name
target_column = 'Diagnosis'

# Map target labels: M (Malignant) -> 1, B (Benign) -> 0
data[target_column] = data[target_column].map({'M': 1, 'B': 0})

# Define features (X) and target (y)
X = data.drop(columns=[target_column, 'id'], errors='ignore')  # Drop 'id' and target column
y = data[target_column]

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Standardize the features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Step 4: Build the Neural Network Model
model = Sequential([
    Dense(32, input_dim=X_train.shape[1], activation='relu'),  # First hidden layer
    Dense(16, activation='relu'),  # Second hidden layer
    Dense(1, activation='sigmoid')  # Output layer for binary classification
])

# Compile the model
model.compile(optimizer=Adam(learning_rate=0.001), loss='binary_crossentropy', metrics=['accuracy'])

# Train the model
history = model.fit(X_train, y_train, epochs=50, batch_size=16, validation_data=(X_test, y_test), verbose=1)

# Step 5: Plot Learning Curves
plt.figure(figsize=(12, 5))

# Plot accuracy
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()

# Plot loss
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()

plt.show()

# Step 6: Model Evaluation
# Predict on test data
y_pred = (model.predict(X_test) > 0.5).astype("int32")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)

# Plot Confusion Matrix
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Benign', 'Malignant'], yticklabels=['Benign', 'Malignant'])
plt.title('Confusion Matrix')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.show()

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Benign', 'Malignant']))

# Step 7: Reflection on Performance
train_acc = history.history['accuracy'][-1]
val_acc = history.history['val_accuracy'][-1]
print(f"\nFinal Training Accuracy: {train_acc * 100:.2f}%")
print(f"Final Validation Accuracy: {val_acc * 100:.2f}%")
print(f"Test Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")

start_time = time.time()

# Fit the model
history = model.fit(X_train, y_train, epochs=50, batch_size=32, validation_data=(X_test, y_test))

# Stop the timer after training finishes
end_time = time.time()

# Calculate the total time
total_time = end_time - start_time
print(f"Total training time: {total_time:.2f} seconds")

