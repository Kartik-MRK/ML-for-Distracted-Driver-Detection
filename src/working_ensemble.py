"""
Working Ensemble System - Uses Only Available/Working Models
This version works around corrupted pickle files by using only working models
"""

import os
import pickle
import numpy as np
import pandas as pd
from tensorflow import keras
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns

class WorkingEnsembleSystem:
    def __init__(self):
        """Initialize with paths to working models only"""
        self.models = {}
        self.scaler = None
        self.class_names = [f'c{i}' for i in range(10)]
        
        # Use only working models for now
        self.model_config = {
            'decision_tree': {'path': 'models/tuned/tuned_decision_tree.pkl', 'needs_scaling': False},
            'neural_network': {'path': 'models/tuned/tuned_neural_network.h5', 'needs_scaling': True}
        }
    
    def load_models(self):
        """Load only the working models"""
        print("🔧 Loading Working Models...")
        print("="*40)
        
        for model_name, config in self.model_config.items():
            filepath = config['path']
            
            if os.path.exists(filepath):
                try:
                    if model_name == 'neural_network':
                        # Load Keras model
                        self.models[model_name] = keras.models.load_model(filepath)
                        print(f"✅ Loaded {model_name} from {filepath}")
                    else:
                        # Load sklearn model
                        with open(filepath, 'rb') as f:
                            self.models[model_name] = pickle.load(f)
                        print(f"✅ Loaded {model_name} from {filepath}")
                except Exception as e:
                    print(f"❌ Failed to load {model_name}: {e}")
            else:
                print(f"❌ {model_name} not found at {filepath}")
        
        print(f"\nWorking models loaded: {len(self.models)}")
        return len(self.models) > 0
    
    def load_test_data(self):
        """Load and split data for evaluation"""
        print("\n📊 Loading test data...")
        
        try:
            data = np.load('data/processed/preprocessed_data.npz')
            X = data['X']
            y = data['y']
            
            # Use same split as during training for consistency
            _, X_test, _, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            
            print(f"Test data loaded: {X_test.shape[0]} samples")
            return X_test, y_test
            
        except FileNotFoundError:
            print("❌ preprocessed_data.npz not found!")
            return None, None
    
    def prepare_data_for_models(self, X_test):
        """Prepare data with scaling for neural network"""
        # Create scaler for neural network
        self.scaler = StandardScaler()
        X_test_scaled = self.scaler.fit_transform(X_test)
        
        return {
            'original': X_test,      # For decision tree
            'scaled': X_test_scaled  # For neural network
        }
    
    def get_individual_predictions(self, X_test, y_test):
        """Get predictions from working models"""
        print("\n🔍 Getting predictions from working models...")
        
        # Prepare data
        data_variants = self.prepare_data_for_models(X_test)
        
        predictions = {}
        accuracies = {}
        
        for model_name, model in self.models.items():
            print(f"  Predicting with {model_name}...")
            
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
    
    def create_ensemble_prediction(self, individual_predictions):
        """Create ensemble prediction using majority voting"""
        if not individual_predictions or len(individual_predictions) < 2:
            print("⚠️ Need at least 2 models for ensemble. Using single model prediction.")
            if individual_predictions:
                return list(individual_predictions.values())[0]
            return None
        
        # Convert to matrix for easier processing
        pred_matrix = np.array([preds for preds in individual_predictions.values()]).T
        
        ensemble_preds = []
        for i in range(len(pred_matrix)):
            votes = pred_matrix[i]
            # Get most frequent prediction
            unique, counts = np.unique(votes, return_counts=True)
            ensemble_preds.append(unique[np.argmax(counts)])
        
        return np.array(ensemble_preds)
    
    def evaluate_working_system(self):
        """Evaluate the working ensemble system"""
        print("🎯 WORKING ENSEMBLE EVALUATION")
        print("="*50)
        print("⚠️ Note: Using only working models (corrupted models excluded)")
        
        # Load models
        if not self.load_models():
            print("❌ No working models found. Aborting evaluation.")
            return
        
        # Load test data
        X_test, y_test = self.load_test_data()
        if X_test is None:
            return
        
        # Get individual predictions
        individual_preds, individual_accs = self.get_individual_predictions(X_test, y_test)
        
        if not individual_preds:
            print("❌ No valid predictions obtained.")
            return
        
        # Create ensemble prediction
        print(f"\n🤝 Creating ensemble prediction...")
        ensemble_pred = self.create_ensemble_prediction(individual_preds)
        
        if ensemble_pred is not None:
            ensemble_accuracy = accuracy_score(y_test, ensemble_pred)
        else:
            print("❌ Failed to create ensemble predictions.")
            return
        
        # Print results
        print(f"\n📊 WORKING SYSTEM RESULTS")
        print("="*40)
        print("Individual Model Performance:")
        for model_name, accuracy in individual_accs.items():
            print(f"  {model_name}: {accuracy:.4f}")
        
        if len(individual_accs) > 1:
            print(f"\n🏆 ENSEMBLE ACCURACY: {ensemble_accuracy:.4f}")
            
            # Check if ensemble beats individual models
            best_individual = max(individual_accs.values())
            improvement = ensemble_accuracy - best_individual
            
            if improvement > 0:
                print(f"🎉 Ensemble improves by {improvement:.4f} over best individual model!")
            else:
                print(f"⚠️ Ensemble is {abs(improvement):.4f} lower than best individual model")
        else:
            print(f"⚠️ Only one model available - no ensemble benefit")
        
        # Detailed classification report
        print(f"\n📋 Classification Report:")
        print(classification_report(y_test, ensemble_pred, 
                                  target_names=[f'Class c{i}' for i in range(10)]))
        
        return {
            'individual_accuracies': individual_accs,
            'ensemble_accuracy': ensemble_accuracy,
            'individual_predictions': individual_preds,
            'ensemble_predictions': ensemble_pred,
            'test_labels': y_test
        }

def main():
    """Run working ensemble evaluation"""
    ensemble = WorkingEnsembleSystem()
    results = ensemble.evaluate_working_system()
    
    if results:
        print("\n✅ Working ensemble evaluation complete!")
        print("\nNext steps to get full ensemble:")
        print("1. 🔧 Retrain corrupted models (SVM, Softmax, Naive Bayes)")
        print("2. 💾 Save models with proper pickle protocol")
        print("3. 🔄 Re-run full ensemble evaluation")
        print("\nFor now, you can use this working ensemble for:")
        print("- 📊 Kaggle submissions")
        print("- 🚀 Testing and validation")

if __name__ == "__main__":
    main()