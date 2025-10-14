"""
Ensemble System for Distracted Driver Detection
Loads all trained models and creates ensemble predictions
"""

import os
import pickle
import numpy as np
import pandas as pd
from tensorflow import keras
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns

class EnsemblePredictor:
    def __init__(self):
        """
        Initialize ensemble predictor with trained models from correct paths
        """
        self.models = {}
        self.scaler = None
        self.class_names = [f'c{i}' for i in range(10)]  # c0, c1, ..., c9
        
        # Define paths for ALL models (we'll try loading all of them)
        self.model_paths = {
            'svm': 'models/trained/svm_classifier.pkl',
            'softmax': 'models/trained/softmax_classifier.pkl', 
            'naive_bayes': 'models/trained/naive_bayes_classifier.pkl',
            'decision_tree': 'models/tuned/tuned_decision_tree.pkl',
            'neural_network': 'models/tuned/tuned_neural_network.h5'
        }
        
    def load_models(self):
        """Load all five models with enhanced error handling"""
        print("🔄 Attempting to load ALL FIVE models...")
        print("📁 Trying different loading methods for pickle files")
        
        # Try to load all models with multiple approaches
        for model_name, filepath in self.model_paths.items():
            if os.path.exists(filepath):
                print(f"\n🔍 Attempting to load {model_name} from {filepath}")
                
                if model_name == 'neural_network':
                    # Load Keras model
                    try:
                        self.models[model_name] = keras.models.load_model(filepath)
                        print(f"✅ Successfully loaded {model_name}")
                    except Exception as e:
                        print(f"❌ Keras loading failed: {e}")
                        
                else:
                    # Try multiple pickle loading methods for traditional ML models
                    loading_success = False
                    
                    # Method 1: Standard pickle load
                    try:
                        with open(filepath, 'rb') as f:
                            self.models[model_name] = pickle.load(f)
                        print(f"✅ Successfully loaded {model_name} (standard pickle)")
                        loading_success = True
                    except Exception as e:
                        print(f"❌ Standard pickle failed: {e}")
                    
                    # Method 2: Try with different encoding if standard fails
                    if not loading_success:
                        try:
                            with open(filepath, 'rb') as f:
                                self.models[model_name] = pickle.load(f, encoding='latin1')
                            print(f"✅ Successfully loaded {model_name} (latin1 encoding)")
                            loading_success = True
                        except Exception as e:
                            print(f"❌ Latin1 encoding failed: {e}")
                    
                    # Method 3: Try with joblib if pickle fails completely
                    if not loading_success:
                        try:
                            import joblib
                            self.models[model_name] = joblib.load(filepath)
                            print(f"✅ Successfully loaded {model_name} (joblib)")
                            loading_success = True
                        except Exception as e:
                            print(f"❌ Joblib loading failed: {e}")
                    
                    if not loading_success:
                        print(f"💔 All loading methods failed for {model_name}")
                        
            else:
                print(f"❌ {filepath} not found")
        
        # Try to load scaler with multiple methods
        print(f"\n🔍 Attempting to load scaler...")
        scaler_path = 'models/trained/scaler.pkl'
        if os.path.exists(scaler_path):
            try:
                with open(scaler_path, 'rb') as f:
                    self.scaler = pickle.load(f)
                print(f"✅ Loaded scaler from {scaler_path}")
            except Exception as e:
                try:
                    with open(scaler_path, 'rb') as f:
                        self.scaler = pickle.load(f, encoding='latin1')
                    print(f"✅ Loaded scaler (latin1 encoding)")
                except Exception as e2:
                    print(f"⚠️ Scaler loading failed: {e2} - will create new one")
        else:
            print("⚠️ Scaler not found - will create new one if needed")
            
        print(f"\n🎯 LOADING SUMMARY:")
        print(f"✅ Successfully loaded: {len(self.models)}/5 models")
        for model_name in self.models.keys():
            print(f"  ✅ {model_name}")
        
        if len(self.models) < 5:
            missing = set(self.model_paths.keys()) - set(self.models.keys())
            print(f"❌ Failed to load: {missing}")
        
        return self.models
    
    def predict_individual(self, X_test):
        """
        Get predictions from each individual model
        
        Args:
            X_test (np.array): Test data
            
        Returns:
            dict: Predictions from each model
        """
        predictions = {}
        
        # Create scaler if not available
        if self.scaler is None:
            self.scaler = StandardScaler()
            self.scaler.fit(X_test)
            print("Created new scaler from test data")
        
        X_scaled = self.scaler.transform(X_test)
        
        for model_name, model in self.models.items():
            print(f"Getting predictions from {model_name}...")
            
            try:
                if model_name == 'neural_network':
                    # Neural network expects scaled data
                    pred_proba = model.predict(X_scaled, verbose=0)
                    predictions[model_name] = np.argmax(pred_proba, axis=1)
                elif model_name == 'decision_tree':
                    # Decision tree uses original data
                    predictions[model_name] = model.predict(X_test)
                else:
                    # Other models use scaled data
                    predictions[model_name] = model.predict(X_scaled)
            except Exception as e:
                print(f"❌ Error with {model_name}: {e}")
                    
        return predictions
    
    def ensemble_predict(self, X_test, method='voting'):
        """
        Create ensemble predictions
        
        Args:
            X_test (np.array): Test data
            method (str): 'voting' or 'weighted'
            
        Returns:
            np.array: Ensemble predictions
        """
        individual_preds = self.predict_individual(X_test)
        
        if not individual_preds:
            raise ValueError("No model predictions available")
        
        # Convert to numpy array for easier manipulation
        pred_matrix = np.array([preds for preds in individual_preds.values()]).T
        
        if method == 'voting':
            # Simple majority voting
            ensemble_preds = []
            for i in range(len(X_test)):
                votes = pred_matrix[i]
                # Get most common prediction
                unique, counts = np.unique(votes, return_counts=True)
                ensemble_preds.append(unique[np.argmax(counts)])
            return np.array(ensemble_preds)
        
        elif method == 'weighted':
            # Weighted voting (you can customize weights based on individual model performance)
            weights = {
                'svm': 0.25,
                'softmax': 0.2,
                'naive_bayes': 0.15,
                'decision_tree': 0.15,
                'neural_network': 0.25
            }
            # Implementation would require probability predictions
            # For now, fallback to voting
            return self.ensemble_predict(X_test, method='voting')
    
    def evaluate_models(self, X_test, y_test):
        """
        Evaluate all models and ensemble
        
        Args:
            X_test (np.array): Test data
            y_test (np.array): True labels
            
        Returns:
            dict: Evaluation results
        """
        results = {}
        
        # Get individual predictions
        individual_preds = self.predict_individual(X_test)
        
        # Evaluate each model
        for model_name, predictions in individual_preds.items():
            accuracy = accuracy_score(y_test, predictions)
            results[model_name] = {
                'accuracy': accuracy,
                'predictions': predictions
            }
            print(f"{model_name} Accuracy: {accuracy:.4f}")
        
        # Evaluate ensemble
        ensemble_preds = self.ensemble_predict(X_test)
        ensemble_accuracy = accuracy_score(y_test, ensemble_preds)
        results['ensemble'] = {
            'accuracy': ensemble_accuracy,
            'predictions': ensemble_preds
        }
        print(f"Ensemble Accuracy: {ensemble_accuracy:.4f}")
        
        return results
    
    def plot_comparison(self, results):
        """Plot model comparison"""
        models = list(results.keys())
        accuracies = [results[model]['accuracy'] for model in models]
        
        plt.figure(figsize=(12, 6))
        bars = plt.bar(models, accuracies, color=['skyblue', 'lightgreen', 'lightcoral', 
                                                 'gold', 'plum', 'darkseagreen'])
        
        # Highlight ensemble
        if 'ensemble' in models:
            ensemble_idx = models.index('ensemble')
            bars[ensemble_idx].set_color('darkblue')
            bars[ensemble_idx].set_alpha(0.8)
        
        plt.title('Model Performance Comparison - Distracted Driver Detection')
        plt.ylabel('Accuracy')
        plt.xlabel('Models')
        plt.xticks(rotation=45)
        plt.ylim(0, 1)
        
        # Add value labels on bars
        for bar, acc in zip(bars, accuracies):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{acc:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.show()
    
    def generate_confusion_matrix(self, y_test, predictions, model_name):
        """Generate confusion matrix for a model"""
        cm = confusion_matrix(y_test, predictions)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.class_names,
                   yticklabels=self.class_names)
        plt.title(f'Confusion Matrix - {model_name}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.show()

def main():
    """Main execution function"""
    print("🚀 Starting FULL 5-Model Ensemble Evaluation...")
    print("� Attempting to load ALL models with enhanced methods")
    
    # Initialize ensemble predictor
    ensemble = EnsemblePredictor()
    
    # Load available working models
    models = ensemble.load_models()
    
    if not models:
        print("❌ No models loaded at all!")
        print("💡 Check file paths and model formats")
        return
    
    if len(models) == 5:
        print("🎉 SUCCESS! All 5 models loaded successfully!")
    else:
        print(f"⚠️ Partial success: {len(models)}/5 models loaded")
        print("🔄 Proceeding with available models...")
    
    # Load test data
    print("\n📊 Loading test data...")
    try:
        data = np.load('data/processed/preprocessed_data.npz')
        X = data['X']
        y = data['y']
        
        # Use same split as training for consistency
        from sklearn.model_selection import train_test_split
        _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        
        print(f"Test data shape: {X_test.shape}")
        print(f"Test labels shape: {y_test.shape}")
        
    except FileNotFoundError:
        print("❌ preprocessed_data.npz not found!")
        print("💡 Run data preprocessing first")
        return
    
    # Evaluate available models
    print("\n🔍 Evaluating available models...")
    results = ensemble.evaluate_models(X_test, y_test)
    
    if not results:
        print("❌ No evaluation results obtained!")
        return
    
    # Plot comparison
    print("\n📈 Generating comparison plots...")
    ensemble.plot_comparison(results)
    
    # Generate confusion matrix for ensemble if available
    if 'ensemble' in results:
        ensemble.generate_confusion_matrix(y_test, results['ensemble']['predictions'], 'Available Models Ensemble')
    
    # Print detailed results
    print("\n📋 Detailed Results:")
    print("="*50)
    for model_name, result in results.items():
        print(f"{model_name.upper()}: {result['accuracy']:.4f}")
    
    print(f"\n✅ Ensemble evaluation complete!")
    print(f"📊 {len(models)}/5 models successfully loaded and evaluated")
    
    if len(models) == 5:
        print("🎉 FULL ENSEMBLE ACHIEVED! All models working together!")
        print("🚀 Ready for optimal Kaggle submission!")
    else:
        print("⚠️ Partial ensemble - some models couldn't be loaded")
        print("💡 Consider retraining missing models for full performance")

if __name__ == "__main__":
    main()