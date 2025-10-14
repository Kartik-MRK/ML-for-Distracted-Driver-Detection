"""
Prediction pipeline for new distracted driver images
Uses the trained ensemble to classify new images
"""

import os
import numpy as np
import cv2
from PIL import Image
import pickle
from tensorflow import keras
from src.ensemble_evaluation import EnsemblePredictor

class DriverPredictor:
    def __init__(self, models_dir="models/trained"):
        """
        Initialize driver behavior predictor
        
        Args:
            models_dir (str): Directory containing trained models
        """
        self.ensemble = EnsemblePredictor(models_dir)
        self.class_labels = {
            0: 'c0 - Safe driving',
            1: 'c1 - Texting (right hand)',
            2: 'c2 - Phone call (right hand)', 
            3: 'c3 - Texting (left hand)',
            4: 'c4 - Phone call (left hand)',
            5: 'c5 - Operating radio',
            6: 'c6 - Drinking',
            7: 'c7 - Reaching behind',
            8: 'c8 - Hair and makeup',
            9: 'c9 - Talking to passenger'
        }
    
    def preprocess_image(self, image_path, target_size=(64, 64)):
        """
        Preprocess a single image for prediction
        
        Args:
            image_path (str): Path to the image
            target_size (tuple): Target size for resizing
            
        Returns:
            np.array: Preprocessed image array
        """
        try:
            # Load and resize image
            img = cv2.imread(image_path)
            if img is None:
                raise ValueError(f"Could not load image: {image_path}")
            
            # Convert BGR to RGB
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Resize to target size
            img = cv2.resize(img, target_size)
            
            # Normalize pixel values to [0, 1]
            img = img.astype(np.float32) / 255.0
            
            # Flatten for traditional ML models
            img_flattened = img.flatten()
            
            return img_flattened.reshape(1, -1)  # Shape: (1, 12288)
            
        except Exception as e:
            print(f"Error preprocessing image {image_path}: {e}")
            return None
    
    def predict_single_image(self, image_path):
        """
        Predict driver behavior for a single image
        
        Args:
            image_path (str): Path to the image
            
        Returns:
            dict: Prediction results
        """
        # Load models if not already loaded
        if not self.ensemble.models:
            print("Loading models...")
            self.ensemble.load_models()
        
        # Preprocess image
        processed_img = self.preprocess_image(image_path)
        if processed_img is None:
            return None
        
        # Get predictions from all models
        individual_preds = self.ensemble.predict_individual(processed_img)
        
        # Get ensemble prediction
        ensemble_pred = self.ensemble.ensemble_predict(processed_img)
        
        # Format results
        results = {
            'image_path': image_path,
            'ensemble_prediction': int(ensemble_pred[0]),
            'ensemble_label': self.class_labels[int(ensemble_pred[0])],
            'individual_predictions': {}
        }
        
        for model_name, pred in individual_preds.items():
            pred_class = int(pred[0])
            results['individual_predictions'][model_name] = {
                'class': pred_class,
                'label': self.class_labels[pred_class]
            }
        
        return results
    
    def predict_batch(self, image_paths):
        """
        Predict driver behavior for multiple images
        
        Args:
            image_paths (list): List of image paths
            
        Returns:
            list: List of prediction results
        """
        results = []
        
        for img_path in image_paths:
            print(f"Processing: {os.path.basename(img_path)}")
            result = self.predict_single_image(img_path)
            if result:
                results.append(result)
        
        return results
    
    def predict_from_directory(self, directory_path, extensions=('.jpg', '.jpeg', '.png')):
        """
        Predict for all images in a directory
        
        Args:
            directory_path (str): Path to directory containing images
            extensions (tuple): Valid image extensions
            
        Returns:
            list: Prediction results
        """
        image_paths = []
        
        for filename in os.listdir(directory_path):
            if filename.lower().endswith(extensions):
                image_paths.append(os.path.join(directory_path, filename))
        
        print(f"Found {len(image_paths)} images in {directory_path}")
        
        return self.predict_batch(image_paths)
    
    def create_submission_file(self, test_directory="data/state-farm-distracted-driver-detection/imgs/test", output_file="final_submission.csv"):
        """
        Create Kaggle submission file using final ensemble
        
        Args:
            test_directory (str): Directory containing test images
            output_file (str): Output CSV file name
        """
        import pandas as pd
        
        print("🏆 Creating Final Kaggle Submission...")
        print("="*50)
        
        # Get predictions for test images
        results = self.predict_from_directory(test_directory)
        
        print(f"Processed {len(results)} test images")
        
        # Format for Kaggle submission
        submission_data = []
        
        for result in results:
            img_name = os.path.basename(result['image_path'])
            pred_class = result['ensemble_prediction']
            
            # Create probability distribution (one-hot encoded for competition format)
            probs = [0.0] * 10
            probs[pred_class] = 1.0
            
            row = [img_name] + probs
            submission_data.append(row)
        
        # Create DataFrame
        columns = ['img'] + [f'c{i}' for i in range(10)]
        submission_df = pd.DataFrame(submission_data, columns=columns)
        
        # Sort by image name for consistency
        submission_df = submission_df.sort_values('img').reset_index(drop=True)
        
        # Save to CSV
        submission_df.to_csv(output_file, index=False)
        print(f"✅ Submission file saved: {output_file}")
        print(f"📊 Total predictions: {len(submission_df)}")
        
        # Display sample predictions
        print("\nSample predictions:")
        print(submission_df.head())
        
        return submission_df

def demo_prediction():
    """Demo function to test prediction pipeline"""
    predictor = DriverPredictor()
    
    # Test with a sample image (you'll need to provide a real image path)
    test_image = "data/state-farm-distracted-driver-detection/imgs/test/img_1.jpg"
    
    if os.path.exists(test_image):
        print("🔍 Testing prediction pipeline...")
        result = predictor.predict_single_image(test_image)
        
        if result:
            print("\n📊 Prediction Results:")
            print(f"Image: {os.path.basename(result['image_path'])}")
            print(f"Ensemble Prediction: {result['ensemble_label']}")
            print("\nIndividual Model Predictions:")
            for model, pred in result['individual_predictions'].items():
                print(f"  {model}: {pred['label']}")
        else:
            print("❌ Prediction failed")
    else:
        print(f"⚠️ Test image not found: {test_image}")
        print("Please provide a valid image path")

if __name__ == "__main__":
    demo_prediction()