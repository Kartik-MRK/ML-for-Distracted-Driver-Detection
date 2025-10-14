"""
Final Ensemble System - Uses Best Version of Each Model
Combines original models (SVM, Softmax, Naive Bayes) with tuned models (Decision Tree, Neural Network)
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

class FinalEnsembleSystem:
    def __init__(self):
        """Initialize with paths to best models"""
        self.models = {}
        self.scaler = None
        self.class_names = [f'c{i}' for i in range(10)]
        
        # Define which version to use for each model
        self.model_config = {
            'svm': {'path': 'models/trained/svm_classifier.pkl', 'version': 'original', 'needs_scaling': True},
            'softmax': {'path': 'models/trained/softmax_classifier.pkl', 'version': 'original', 'needs_scaling': True},
            'naive_bayes': {'path': 'models/trained/naive_bayes_classifier.pkl', 'version': 'original', 'needs_scaling': True},
            'decision_tree': {'path': 'models/tuned/tuned_decision_tree.pkl', 'version': 'tuned', 'needs_scaling': False},
            'neural_network': {'path': 'models/tuned/tuned_neural_network.h5', 'version': 'tuned', 'needs_scaling': True}
        }
    
    def load_models(self):
        """Load the best version of each model"""
        print("🔧 Loading Final Ensemble Models...")
        print("="*50)
        
        for model_name, config in self.model_config.items():
            filepath = config['path']
            
            if os.path.exists(filepath):
                if model_name == 'neural_network':
                    # Load Keras model
                    self.models[model_name] = keras.models.load_model(filepath)
                    print(f"✅ Loaded {model_name} ({config['version']}) from {filepath}")
                else:
                    # Load sklearn model
                    with open(filepath, 'rb') as f:
                        self.models[model_name] = pickle.load(f)
                    print(f"✅ Loaded {model_name} ({config['version']}) from {filepath}")
            else:
                print(f"❌ {model_name} not found at {filepath}")
        
        # Load or create scaler
        scaler_path = 'models/trained/scaler.pkl'
        if os.path.exists(scaler_path):
            with open(scaler_path, 'rb') as f:
                self.scaler = pickle.load(f)
            print("✅ Loaded scaler")
        else:
            print("⚠️ No scaler found - will create one if needed")
        
        print(f"\nTotal models loaded: {len(self.models)}/5")
        return len(self.models) == 5
    
    def load_test_data(self):
        """Load and split data for final evaluation"""
        print("\n📊 Loading test data...")
        
        try:
            data = np.load('data/processed/preprocessed_data.npz')
            X = data['X']
            y = data['y']
            
            # Use same split as during training for consistency
            from sklearn.model_selection import train_test_split
            _, X_test, _, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            
            print(f"Test data loaded: {X_test.shape[0]} samples")
            return X_test, y_test
            
        except FileNotFoundError:
            print("❌ preprocessed_data.npz not found!")
            return None, None
    
    def prepare_data_for_models(self, X_test):
        """Prepare data with appropriate scaling for each model"""
        # Create scaler if needed
        if self.scaler is None:
            from sklearn.preprocessing import StandardScaler
            self.scaler = StandardScaler()
            # Fit on the test data (not ideal, but necessary if no saved scaler)
            self.scaler.fit(X_test)
        
        X_test_scaled = self.scaler.transform(X_test)
        
        return {
            'original': X_test,      # For decision tree
            'scaled': X_test_scaled  # For other models
        }
    
    def get_individual_predictions(self, X_test, y_test):
        """Get predictions from each model"""
        print("\n🔍 Getting individual model predictions...")
        
        # Prepare data
        data_variants = self.prepare_data_for_models(X_test)
        
        predictions = {}
        accuracies = {}
        
        for model_name, model in self.models.items():
            print(f"  Predicting with {model_name} ({self.model_config[model_name]['version']})...")
            
            # Choose appropriate data format
            if self.model_config[model_name]['needs_scaling']:
                X_input = data_variants['scaled']
            else:
                X_input = data_variants['original']
            
            try:
                if model_name == 'neural_network':
                    # Neural network returns probabilities
                    pred_proba = model.predict(X_input, verbose=0)
                    pred = np.argmax(pred_proba, axis=1)
                else:
                    # Traditional ML models
                    pred = model.predict(X_input)
                
                predictions[model_name] = pred
                accuracy = accuracy_score(y_test, pred)
                accuracies[model_name] = accuracy
                
                print(f"    ✅ {model_name}: {accuracy:.4f} accuracy")
                
            except Exception as e:
                print(f"    ❌ Error with {model_name}: {e}")
        
        return predictions, accuracies
    
    def create_ensemble_prediction(self, individual_predictions, method='voting'):
        """Create ensemble prediction using voting"""
        if not individual_predictions:
            return None
        
        # Convert to matrix for easier processing
        pred_matrix = np.array([preds for preds in individual_predictions.values()]).T
        
        if method == 'voting':
            ensemble_preds = []
            for i in range(len(pred_matrix)):
                votes = pred_matrix[i]
                # Get most frequent prediction
                unique, counts = np.unique(votes, return_counts=True)
                ensemble_preds.append(unique[np.argmax(counts)])
            return np.array(ensemble_preds)
        
        elif method == 'weighted':
            # Weight based on individual accuracies (you can implement this)
            return self.create_ensemble_prediction(individual_predictions, method='voting')
    
    def evaluate_final_system(self):
        """Complete evaluation of the final ensemble system"""
        print("🎯 FINAL ENSEMBLE EVALUATION")
        print("="*60)
        
        # Load models
        if not self.load_models():
            print("❌ Failed to load all models. Aborting evaluation.")
            return
        
        # Load test data
        X_test, y_test = self.load_test_data()
        if X_test is None:
            return
        
        # Get individual predictions
        individual_preds, individual_accs = self.get_individual_predictions(X_test, y_test)
        
        # Create ensemble prediction
        print(f"\n🤝 Creating ensemble prediction...")
        ensemble_pred = self.create_ensemble_prediction(individual_preds)
        ensemble_accuracy = accuracy_score(y_test, ensemble_pred)
        
        # Print results
        print(f"\n📊 FINAL RESULTS SUMMARY")
        print("="*50)
        print("Individual Model Performance:")
        for model_name, accuracy in individual_accs.items():
            version = self.model_config[model_name]['version']
            print(f"  {model_name} ({version}): {accuracy:.4f}")
        
        print(f"\n🏆 ENSEMBLE ACCURACY: {ensemble_accuracy:.4f}")
        
        # Detailed classification report
        print(f"\n📋 Ensemble Classification Report:")
        print(classification_report(y_test, ensemble_pred, 
                                  target_names=[f'Class c{i}' for i in range(10)]))
        
        # Check if ensemble beats individual models
        best_individual = max(individual_accs.values())
        improvement = ensemble_accuracy - best_individual
        
        if improvement > 0:
            print(f"🎉 Ensemble improves by {improvement:.4f} over best individual model!")
        else:
            print(f"⚠️ Ensemble is {abs(improvement):.4f} lower than best individual model")
        
        return {
            'individual_accuracies': individual_accs,
            'ensemble_accuracy': ensemble_accuracy,
            'individual_predictions': individual_preds,
            'ensemble_predictions': ensemble_pred,
            'test_labels': y_test
        }
    
    def create_confusion_matrix(self, y_true, y_pred, title="Ensemble Confusion Matrix"):
        """Create and display confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.class_names,
                   yticklabels=self.class_names)
        plt.title(title)
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.show()
        
        return cm

def main():
    """Run final ensemble evaluation"""
    ensemble = FinalEnsembleSystem()
    results = ensemble.evaluate_final_system()
    
    if results:
        # Create confusion matrix for ensemble
        ensemble.create_confusion_matrix(
            results['test_labels'], 
            results['ensemble_predictions'],
            "Final Ensemble Confusion Matrix"
        )
        
        print("\n✅ Final ensemble evaluation complete!")
        print("\nYour next steps:")
        print("1. 📊 Create Kaggle submission file")
        print("2. 🚀 Deploy for real-world testing")
        print("3. 📝 Document your results")

if __name__ == "__main__":
    main()