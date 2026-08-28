# Import necessary libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
 
# Step 1: Load the Breast Cancer Dataset
# Replace 'breast_cancer_wdbc.csv' with your dataset's file path
data = pd.read_csv('breast_cancer.csv')
 
# Step 2: Preprocess the Dataset
# Map target labels: M (Malignant) -> 1, B (Benign) -> 0
data['Diagnosis'] = data['Diagnosis'].map({'M': 1, 'B': 0})
 
# Define features (X) and target (y)
X = data.drop(columns=['Diagnosis', 'ID'], errors='ignore')  # Drop 'ID' and target column
y = data['Diagnosis']
 
# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
 
# Standardize the features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
 
# Step 3: Build the Deep Learning Neural Network
deep_model = Sequential([
    Dense(128, input_dim=X_train.shape[1], activation='relu'),  # First hidden layer
    Dropout(0.2),  # Dropout for regularization
    Dense(64, activation='relu'),  # Second hidden layer
    Dropout(0.2),
    Dense(32, activation='relu'),  # Third hidden layer
    Dense(1, activation='sigmoid')  # Output layer for binary classification
])
 
# Step 4: Compile the Model
deep_model.compile(optimizer=Adam(learning_rate=0.001),
                   loss='binary_crossentropy',
                   metrics=['accuracy'])
 
# Step 5: Train the Model
deep_history = deep_model.fit(
    X_train,
    y_train,
    epochs=100,
    batch_size=32,
    validation_data=(X_test, y_test),
    verbose=1
)
 
# Step 6: Evaluate the Model
y_deep_pred = (deep_model.predict(X_test) > 0.5).astype("int32")
deep_cm = confusion_matrix(y_test, y_deep_pred)
 
# Print the classification report
print("\nClassification Report:")
print(classification_report(y_test, y_deep_pred, target_names=['Benign', 'Malignant']))
 
# Step 7: Plot Learning Curves
plt.figure(figsize=(12, 5))
 
# Plot accuracy
plt.subplot(1, 2, 1)
plt.plot(deep_history.history['accuracy'], label='Training Accuracy')
plt.plot(deep_history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
 
# Plot loss
plt.subplot(1, 2, 2)
plt.plot(deep_history.history['loss'], label='Training Loss')
plt.plot(deep_history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
 
plt.show()
 
# Confusion Matrix Visualization
plt.figure(figsize=(6, 5))
sns.heatmap(deep_cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Benign', 'Malignant'],
            yticklabels=['Benign', 'Malignant'])
plt.title('Confusion Matrix')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.show()