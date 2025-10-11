"""
Data preprocessing module for distracted driver detection.

This module contains functions for:
- Loading and preprocessing image data
- Image resizing, normalization, and flattening
- Data augmentation
- Dataset splitting
- Feature extraction
"""

import os
import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tqdm import tqdm
from pathlib import Path


class DataPreprocessor:
    """Class for preprocessing distracted driver detection data."""
    
    def __init__(self, data_path, img_size=(224, 224)):
        """
        Initialize the preprocessor.
        
        Args:
            data_path (str): Path to the dataset
            img_size (tuple): Target image size (height, width)
        """
        self.data_path = data_path
        self.img_size = img_size
        self.classes = []
        
    def load_data(self):
        """Load image data and labels from the dataset directory."""
        # Implementation will depend on your dataset structure
        pass
    
    def create_augmentation_pipeline(self):
        """Create data augmentation pipeline."""
        transform = A.Compose([
            A.Resize(height=self.img_size[0], width=self.img_size[1]),
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.2),
            A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.05, rotate_limit=15, p=0.5),
            A.RGBShift(r_shift_limit=15, g_shift_limit=15, b_shift_limit=15, p=0.5),
            A.RandomGamma(p=0.2),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
        return transform
    
    def preprocess_image(self, image_path):
        """
        Preprocess a single image.
        
        Args:
            image_path (str): Path to the image
            
        Returns:
            np.ndarray: Preprocessed image
        """
        # Load image
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Resize
        image = cv2.resize(image, self.img_size)
        
        # Normalize
        image = image.astype(np.float32) / 255.0
        
        return image
    
    def split_data(self, X, y, test_size=0.2, val_size=0.1):
        """
        Split data into train, validation, and test sets.
        
        Args:
            X: Features
            y: Labels
            test_size (float): Test set proportion
            val_size (float): Validation set proportion
            
        Returns:
            tuple: Train, validation, and test sets
        """
        # First split: train+val and test
        X_train_val, X_test, y_train_val, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        # Second split: train and val
        val_ratio = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_val, y_train_val, test_size=val_ratio, random_state=42, stratify=y_train_val
        )
        
        return X_train, X_val, X_test, y_train, y_val, y_test


# Define the image size from the paper
IMG_SIZE = 64

def preprocess_image(image_path):
    """Reads, resizes, normalizes, and flattens an image."""
    img = cv2.imread(image_path)
    # Resize the image
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    # Normalize pixel values to the [0, 1] range
    img = img.astype('float32') / 255.0
    # Flatten the image into a 1D vector
    return img.flatten()

def load_and_preprocess_data():
    """Load and preprocess all training images."""
    # Get paths
    script_dir = Path(__file__).parent
    project_root = script_dir.parent
    train_img_dir = project_root / 'data' / 'state-farm-distracted-driver-detection' / 'imgs' / 'train'
    
    # Prepare to load data
    X = []
    y = []
    
    # Map class names (e.g., 'c0') to integer labels (0)
    class_to_int = {f'c{i}': i for i in range(10)}
    
    print("Preprocessing images...")
    # Iterate through each class folder in the training directory
    for class_name in sorted(os.listdir(train_img_dir)):
        if class_name.startswith('c'):
            class_dir = train_img_dir / class_name
            class_label = class_to_int[class_name]
            
            # Process each image in the class folder
            for img_name in tqdm(os.listdir(class_dir), desc=f'Processing {class_name}'):
                img_path = class_dir / img_name
                
                # Append the processed vector and its label
                X.append(preprocess_image(str(img_path)))
                y.append(class_label)
    
    # Convert lists to NumPy arrays
    X = np.array(X)
    y = np.array(y)
    
    print(f"\nPreprocessing complete.")
    print(f"Shape of feature matrix (X): {X.shape}")
    print(f"Shape of label vector (y): {y.shape}")
    
    return X, y

def save_preprocessed_data(X, y, filename='preprocessed_data.npz'):
    """Save preprocessed data to avoid reprocessing."""
    script_dir = Path(__file__).parent
    project_root = script_dir.parent
    save_path = project_root / 'data' / 'processed' / filename
    
    # Create processed directory if it doesn't exist
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    np.savez_compressed(save_path, X=X, y=y)
    print(f"Preprocessed data saved to: {save_path}")

def load_preprocessed_data(filename='preprocessed_data.npz'):
    """Load previously saved preprocessed data."""
    script_dir = Path(__file__).parent
    project_root = script_dir.parent
    load_path = project_root / 'data' / 'processed' / filename
    
    if load_path.exists():
        data = np.load(load_path)
        X, y = data['X'], data['y']
        print(f"Loaded preprocessed data from: {load_path}")
        print(f"X shape: {X.shape}, y shape: {y.shape}")
        return X, y
    else:
        print(f"No saved data found at: {load_path}")
        return None, None

def split_and_encode_data(X, y):
    """Split data and encode labels."""
    # Split the data into 80% training and 20% validation sets
    X_train, X_val, y_train, y_val = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,  # for reproducibility
        stratify=y        # to maintain class distribution
    )
    
    # One-hot encode the labels
    y_train_one_hot = to_categorical(y_train, num_classes=10)
    y_val_one_hot = to_categorical(y_val, num_classes=10)
    
    print(f"Training data shape: {X_train.shape}")
    print(f"Validation data shape: {X_val.shape}")
    print(f"One-hot encoded training labels shape: {y_train_one_hot.shape}")
    print(f"Example original label: {y_train[0]}")
    print(f"Example one-hot encoded label: {y_train_one_hot[0]}")
    
    return X_train, X_val, y_train, y_val, y_train_one_hot, y_val_one_hot

if __name__ == "__main__":
    # Try to load existing preprocessed data first
    X, y = load_preprocessed_data()
    
    if X is None:
        # If no saved data, preprocess from scratch
        print("No saved data found. Processing images from scratch...")
        X, y = load_and_preprocess_data()
        # Save for future use
        save_preprocessed_data(X, y)
    
    # Split and encode the data
    X_train, X_val, y_train, y_val, y_train_one_hot, y_val_one_hot = split_and_encode_data(X, y)