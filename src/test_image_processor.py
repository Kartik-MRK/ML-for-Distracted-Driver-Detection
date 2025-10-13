"""
Test Image Processing Pipeline
This will be used AFTER hyperparameter tuning for final evaluation and submissions
"""

import os
import cv2
import numpy as np
from pathlib import Path

class TestImageProcessor:
    """Process test images for final evaluation and Kaggle submission"""
    
    def __init__(self, test_dir="data/state-farm-distracted-driver-detection/imgs/test"):
        self.test_dir = test_dir
        self.img_size = (64, 64)  # Same as training data
    
    def preprocess_test_images(self):
        """
        Preprocess all test images for prediction
        This runs AFTER hyperparameter tuning
        """
        print("🔍 Processing test images for final evaluation...")
        
        test_images = []
        image_names = []
        
        # Get all test image files
        test_files = sorted([f for f in os.listdir(self.test_dir) if f.endswith('.jpg')])
        print(f"Found {len(test_files)} test images")
        
        for img_file in test_files:
            img_path = os.path.join(self.test_dir, img_file)
            
            # Load and preprocess image (same as training preprocessing)
            img = cv2.imread(img_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, self.img_size)
            img = img.astype(np.float32) / 255.0
            img_flattened = img.flatten()
            
            test_images.append(img_flattened)
            image_names.append(img_file)
        
        # Convert to numpy array
        X_test = np.array(test_images)
        
        print(f"Test images processed: {X_test.shape}")
        return X_test, image_names
    
    def save_processed_test_data(self):
        """Save processed test data for quick loading"""
        X_test, image_names = self.preprocess_test_images()
        
        np.savez('data/processed/test_data.npz', 
                 X=X_test, 
                 image_names=image_names)
        
        print("✅ Test data saved to data/processed/test_data.npz")
        return X_test, image_names

# This will be used AFTER hyperparameter tuning
if __name__ == "__main__":
    print("📝 NOTE: This script is for AFTER hyperparameter tuning")
    print("Current step: Run hyperparameter tuning first!")
    
    # Uncomment when ready to process test images
    # processor = TestImageProcessor()
    # X_test, image_names = processor.save_processed_test_data()