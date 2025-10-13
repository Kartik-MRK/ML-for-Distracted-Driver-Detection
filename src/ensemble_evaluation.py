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
    def __init__(self, models_dir="models/trained"):
        """
        Initialize ensemble predictor with trained models
        
        Args:
            models_dir (str): Directory containing trained model files
        """
        self.models_dir = models_dir
        self.models = {}
        self.scaler = None
        self.class_names = [f'c{i}' for i in range(10)]  # c0, c1, ..., c9
        
    def load_models(self):
        """Load all trained models from files"""
        print("Loading trained models...")
        
        # Load traditional ML models (.pkl files)
        model_files = {
            'svm': 'svm_model.pkl',
            'softmax': 'softmax_model.pkl', 
            'naive_bayes': 'naive_bayes_model.pkl',
            'decision_tree': 'decision_tree_model.pkl'
        }
        
        for model_name, filename in model_files.items():
            filepath = os.path.join(self.models_dir, filename)
            if os.path.exists(filepath):
                with open(filepath, 'rb') as f:
                    self.models[model_name] = pickle.load(f)
                print(f"✅ Loaded {model_name} model")
            else:
                print(f"❌ {filename} not found")
        
        # Load neural network model (.h5 file)
        nn_path = os.path.join(self.models_dir, 'neural_network_model.h5')
        if os.path.exists(nn_path):
            self.models['neural_network'] = keras.models.load_model(nn_path)
            print("✅ Loaded neural network model")
        else:
            print("❌ neural_network_model.h5 not found")
            
        # Load scaler if exists
        scaler_path = os.path.join(self.models_dir, 'scaler.pkl')
        if os.path.exists(scaler_path):
            with open(scaler_path, 'rb') as f:
                self.scaler = pickle.load(f)
            print("✅ Loaded data scaler")
        else:
            print("⚠️ Scaler not found - will create new one if needed")
            
        print(f"Total models loaded: {len(self.models)}")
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
        
        # Prepare data for traditional ML models (may need scaling)
        X_scaled = X_test
        if self.scaler:
            X_scaled = self.scaler.transform(X_test)
        
        for model_name, model in self.models.items():
            print(f"Getting predictions from {model_name}...")
            
            if model_name == 'neural_network':
                # Neural network expects original data format
                pred_proba = model.predict(X_test, verbose=0)
                predictions[model_name] = np.argmax(pred_proba, axis=1)
            else:
                # Traditional ML models
                try:
                    predictions[model_name] = model.predict(X_scaled)
                except Exception as e:
                    print(f"Error with {model_name}: {e}")
                    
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
    print("🚀 Starting Ensemble Evaluation...")
    
    # Initialize ensemble predictor
    ensemble = EnsemblePredictor()
    
    # Load all trained models
    models = ensemble.load_models()
    
    if not models:
        print("❌ No models found! Please download your trained models first.")
        return
    
    # Load test data
    print("\n📊 Loading test data...")
    data = np.load('data/processed/preprocessed_data.npz')
    X = data['X']
    y = data['y']
    
    # Use a portion for testing (since you already have train/test split from Colab)
    from sklearn.model_selection import train_test_split
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print(f"Test data shape: {X_test.shape}")
    print(f"Test labels shape: {y_test.shape}")
    
    # Evaluate all models
    print("\n🔍 Evaluating models...")
    results = ensemble.evaluate_models(X_test, y_test)
    
    # Plot comparison
    print("\n📈 Generating comparison plots...")
    ensemble.plot_comparison(results)
    
    # Generate confusion matrix for ensemble
    ensemble.generate_confusion_matrix(y_test, results['ensemble']['predictions'], 'Ensemble')
    
    # Print detailed results
    print("\n📋 Detailed Results:")
    print("="*50)
    for model_name, result in results.items():
        print(f"{model_name.upper()}: {result['accuracy']:.4f}")
    
    print("✅ Ensemble evaluation complete!")

if __name__ == "__main__":
    main()