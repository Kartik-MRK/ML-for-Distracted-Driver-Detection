"""
Test script to verify the baseline model works with preprocessed data.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from src.model import create_baseline_model
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical

def test_model():
    """Test the baseline model with preprocessed data."""
    
    print("Loading preprocessed data...")
    # Load the preprocessed data
    data = np.load('data/processed/preprocessed_data.npz')
    X = data['X']  # Shape: (22424, 12288) - flattened images
    y = data['y']  # Shape: (22424,) - class labels
    
    print(f"Data loaded successfully!")
    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")
    print(f"Number of classes: {len(np.unique(y))}")
    
    # Convert labels to categorical (one-hot encoding)
    y_categorical = to_categorical(y, num_classes=10)
    print(f"y_categorical shape: {y_categorical.shape}")
    
    # Split data for testing
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_categorical, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\nData split:")
    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape: {X_test.shape}")
    print(f"y_train shape: {y_train.shape}")
    print(f"y_test shape: {y_test.shape}")
    
    # Create the model with correct input shape
    print(f"\nCreating baseline model with input shape: {X_train.shape[1:]}")
    model = create_baseline_model(input_shape=X_train.shape[1:])
    
    # Print the model summary
    print("\nModel Architecture:")
    model.summary()
    
    print(f"\nModel created successfully! ✅")
    print(f"Total parameters: {model.count_params():,}")
    
    return model, X_train, X_test, y_train, y_test

if __name__ == "__main__":
    model, X_train, X_test, y_train, y_test = test_model()