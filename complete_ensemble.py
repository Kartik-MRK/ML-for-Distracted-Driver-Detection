"""
Complete ensemble system combining all 5 classification methods:
1. SVM
2. Softmax Regression  
3. Naive Bayes
4. Decision Tree
5. Two-layer Neural Network
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from src.classifiers import MultipleClassifiers
from src.model import create_baseline_model
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import accuracy_score, classification_report
import warnings
warnings.filterwarnings('ignore')


class CompleteEnsembleSystem:
    """Complete system with all 5 classifiers including neural network."""
    
    def __init__(self):
        """Initialize the complete ensemble system."""
        self.traditional_classifiers = MultipleClassifiers()
        self.neural_network = None
        self.all_predictions = {}
        
    def prepare_neural_network_data(self, X_train, X_test, y_train, y_test):
        """Prepare data for neural network (needs one-hot encoding)."""
        
        # Convert labels to categorical for neural network
        y_train_nn = to_categorical(y_train, num_classes=10)
        y_test_nn = to_categorical(y_test, num_classes=10)
        
        return X_train, X_test, y_train_nn, y_test_nn
    
    def train_neural_network(self, X_train, y_train_nn):
        """Train the two-layer neural network."""
        
        print("\n" + "="*50)
        print("🧠 Training Two-Layer Neural Network")
        print("="*50)
        
        # Create model
        self.neural_network = create_baseline_model(input_shape=X_train.shape[1:])
        
        # Train model
        print("🚀 Training neural network...")
        history = self.neural_network.fit(
            X_train, y_train_nn,
            epochs=50,
            batch_size=32,
            validation_split=0.2,
            verbose=1
        )
        
        print("✅ Neural network training completed!")
        return history
    
    def evaluate_neural_network(self, X_test, y_test, y_test_nn):
        """Evaluate neural network performance."""
        
        print("\n🔍 Evaluating Neural Network...")
        
        # Get predictions
        nn_pred_proba = self.neural_network.predict(X_test)
        nn_pred = np.argmax(nn_pred_proba, axis=1)
        
        # Calculate accuracy
        nn_accuracy = accuracy_score(y_test, nn_pred)
        
        print(f"✅ Neural Network Accuracy: {nn_accuracy:.4f} ({nn_accuracy*100:.2f}%)")
        
        # Classification report
        print(f"\n📋 Neural Network Classification Report:")
        print(classification_report(y_test, nn_pred, target_names=[f'Class_{i}' for i in range(10)]))
        
        return nn_accuracy, nn_pred
    
    def create_meta_ensemble(self, X_test, y_test):
        """Create final ensemble combining all 5 methods."""
        
        print("\n" + "="*50)
        print("🎯 Creating Meta-Ensemble (All 5 Methods)")
        print("="*50)
        
        # Get predictions from all methods
        all_predictions = []
        method_names = []
        
        # 1. Traditional classifiers predictions
        for name, model in self.traditional_classifiers.trained_models.items():
            pred = model.predict(X_test)
            all_predictions.append(pred)
            method_names.append(name)
            print(f"✅ Got predictions from {name.upper()}")
        
        # 2. Neural network predictions
        nn_pred_proba = self.neural_network.predict(X_test, verbose=0)
        nn_pred = np.argmax(nn_pred_proba, axis=1)
        all_predictions.append(nn_pred)
        method_names.append('neural_network')
        print(f"✅ Got predictions from NEURAL NETWORK")
        
        # 3. Combine predictions using majority voting
        all_predictions = np.array(all_predictions)  # Shape: (5, n_samples)
        
        # Majority voting
        final_predictions = []
        for i in range(all_predictions.shape[1]):  # For each sample
            sample_predictions = all_predictions[:, i]
            # Get most common prediction
            unique, counts = np.unique(sample_predictions, return_counts=True)
            majority_vote = unique[np.argmax(counts)]
            final_predictions.append(majority_vote)
        
        final_predictions = np.array(final_predictions)
        
        # Calculate ensemble accuracy
        ensemble_accuracy = accuracy_score(y_test, final_predictions)
        
        print(f"\n🎊 FINAL ENSEMBLE ACCURACY: {ensemble_accuracy:.4f} ({ensemble_accuracy*100:.2f}%)")
        
        # Classification report
        print(f"\n📋 Final Ensemble Classification Report:")
        print(classification_report(y_test, final_predictions, target_names=[f'Class_{i}' for i in range(10)]))
        
        return ensemble_accuracy, final_predictions, method_names
    
    def run_complete_pipeline(self):
        """Run the complete pipeline with all 5 classification methods."""
        
        print("🎯 COMPLETE ENSEMBLE SYSTEM - 5 CLASSIFICATION METHODS")
        print("="*70)
        print("Methods: SVM, Softmax, Naive Bayes, Decision Tree, Neural Network")
        print("="*70)
        
        # 1. Load and split data
        X_train, X_test, y_train, y_test = self.traditional_classifiers.load_data()
        
        # 2. Train and evaluate traditional classifiers (4 methods)
        print("\n🔧 PHASE 1: Traditional ML Classifiers")
        self.traditional_classifiers.train_all_classifiers(X_train, y_train)
        traditional_results = self.traditional_classifiers.evaluate_classifiers(X_test, y_test)
        
        # 3. Prepare data for neural network
        X_train_nn, X_test_nn, y_train_nn, y_test_nn = self.prepare_neural_network_data(
            X_train, X_test, y_train, y_test
        )
        
        # 4. Train and evaluate neural network (5th method)
        print("\n🧠 PHASE 2: Neural Network")
        history = self.train_neural_network(X_train_nn, y_train_nn)
        nn_accuracy, nn_pred = self.evaluate_neural_network(X_test_nn, y_test, y_test_nn)
        
        # 5. Create final meta-ensemble
        print("\n🤝 PHASE 3: Meta-Ensemble Creation")
        final_accuracy, final_predictions, method_names = self.create_meta_ensemble(X_test, y_test)
        
        # 6. Save models
        self.traditional_classifiers.save_models()
        self.neural_network.save('models/neural_network_model.h5')
        print("💾 All models saved!")
        
        # 7. Final summary
        print("\n" + "="*70)
        print("🏆 FINAL RESULTS - ALL 5 CLASSIFICATION METHODS")
        print("="*70)
        
        print("Individual Method Accuracies:")
        for name, results in traditional_results.items():
            accuracy = results['accuracy']
            print(f"  {name.upper():20}: {accuracy:.4f} ({accuracy*100:.2f}%)")
        
        print(f"  {'NEURAL NETWORK':20}: {nn_accuracy:.4f} ({nn_accuracy*100:.2f}%)")
        print(f"\n🎊 FINAL ENSEMBLE:      {final_accuracy:.4f} ({final_accuracy*100:.2f}%)")
        
        return {
            'traditional_results': traditional_results,
            'nn_accuracy': nn_accuracy,
            'final_ensemble_accuracy': final_accuracy,
            'method_names': method_names
        }


def main():
    """Main function to run complete ensemble system."""
    
    # Create complete ensemble system
    ensemble_system = CompleteEnsembleSystem()
    
    # Run complete pipeline
    results = ensemble_system.run_complete_pipeline()
    
    return ensemble_system, results


if __name__ == "__main__":
    ensemble_system, results = main()