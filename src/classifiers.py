"""
Multiple classification methods for distracted driver detection.

This module implements the 5 classifiers mentioned in the research paper:
1. SVM (Support Vector Machine)
2. Softmax Regression (Logistic Regression)
3. Naive Bayes
4. Decision Tree
5. Two-layer Neural Network (already in model.py)
"""

import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
import joblib
import os


class MultipleClassifiers:
    """Class containing all 5 classification methods for ensemble learning."""
    
    def __init__(self):
        """Initialize all classifiers."""
        self.classifiers = {}
        self.trained_models = {}
        self.setup_classifiers()
        
    def setup_classifiers(self):
        """Initialize all 5 classifiers with optimal parameters."""
        
        # 1. SVM Classifier
        self.classifiers['svm'] = SVC(
            kernel='rbf',
            C=1.0,
            gamma='scale',
            probability=True,  # Enable probability predictions for ensemble
            random_state=42
        )
        
        # 2. Softmax Regression (Logistic Regression for multi-class)
        self.classifiers['softmax'] = LogisticRegression(
            multi_class='multinomial',
            solver='lbfgs',
            max_iter=1000,
            random_state=42
        )
        
        # 3. Naive Bayes
        self.classifiers['naive_bayes'] = GaussianNB()
        
        # 4. Decision Tree
        self.classifiers['decision_tree'] = DecisionTreeClassifier(
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42
        )
        
        print("✅ All 4 traditional classifiers initialized")
        print("📝 Note: Two-layer Neural Network is in src/model.py")
    
    def load_data(self, data_path='data/processed/preprocessed_data.npz'):
        """Load and prepare data for traditional ML classifiers."""
        
        print("Loading preprocessed data...")
        data = np.load(data_path)
        
        X = data['X']  # Shape: (22424, 12288) - flattened images
        y = data['y']  # Shape: (22424,) - class labels
        
        print(f"Data loaded: X{X.shape}, y{y.shape}")
        print(f"Classes: {np.unique(y)}")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"Training set: {X_train.shape[0]} samples")
        print(f"Test set: {X_test.shape[0]} samples")
        
        return X_train, X_test, y_train, y_test
    
    def train_all_classifiers(self, X_train, y_train):
        """Train all traditional ML classifiers."""
        
        print("\n" + "="*50)
        print("🚀 Training All Classifiers")
        print("="*50)
        
        for name, classifier in self.classifiers.items():
            print(f"\n📚 Training {name.upper()}...")
            
            try:
                classifier.fit(X_train, y_train)
                self.trained_models[name] = classifier
                print(f"✅ {name.upper()} training completed")
                
            except Exception as e:
                print(f"❌ Error training {name}: {e}")
        
        print(f"\n✅ All {len(self.trained_models)} classifiers trained successfully!")
    
    def evaluate_classifiers(self, X_test, y_test):
        """Evaluate all trained classifiers."""
        
        print("\n" + "="*50)
        print("📊 Evaluating All Classifiers")
        print("="*50)
        
        results = {}
        
        for name, model in self.trained_models.items():
            print(f"\n🔍 Evaluating {name.upper()}...")
            
            try:
                # Make predictions
                y_pred = model.predict(X_test)
                accuracy = accuracy_score(y_test, y_pred)
                
                # Store results
                results[name] = {
                    'accuracy': accuracy,
                    'predictions': y_pred,
                    'model': model
                }
                
                print(f"✅ {name.upper()} Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
                
                # Detailed classification report
                print(f"\n📋 {name.upper()} Classification Report:")
                print(classification_report(y_test, y_pred, target_names=[f'Class_{i}' for i in range(10)]))
                
            except Exception as e:
                print(f"❌ Error evaluating {name}: {e}")
        
        return results
    
    def create_ensemble(self, X_train, y_train):
        """Create ensemble of all classifiers using voting."""
        
        print("\n" + "="*50)
        print("🤝 Creating Ensemble Classifier")
        print("="*50)
        
        # Prepare estimators for ensemble
        estimators = []
        for name, model in self.trained_models.items():
            estimators.append((name, model))
        
        # Create voting classifier (soft voting for probability-based ensemble)
        ensemble = VotingClassifier(
            estimators=estimators,
            voting='soft'  # Use probability predictions
        )
        
        print(f"📦 Ensemble created with {len(estimators)} classifiers:")
        for name, _ in estimators:
            print(f"   - {name.upper()}")
        
        # Train ensemble
        print("\n🚀 Training ensemble...")
        ensemble.fit(X_train, y_train)
        
        self.ensemble_model = ensemble
        print("✅ Ensemble training completed!")
        
        return ensemble
    
    def evaluate_ensemble(self, X_test, y_test):
        """Evaluate the ensemble classifier."""
        
        print("\n" + "="*50)
        print("🎯 Evaluating Ensemble Performance")
        print("="*50)
        
        # Make predictions
        ensemble_pred = self.ensemble_model.predict(X_test)
        ensemble_accuracy = accuracy_score(y_test, ensemble_pred)
        
        print(f"🎊 Ensemble Accuracy: {ensemble_accuracy:.4f} ({ensemble_accuracy*100:.2f}%)")
        
        # Detailed report
        print(f"\n📋 Ensemble Classification Report:")
        print(classification_report(y_test, ensemble_pred, target_names=[f'Class_{i}' for i in range(10)]))
        
        return ensemble_accuracy, ensemble_pred
    
    def save_models(self, save_dir='models/'):
        """Save all trained models."""
        
        os.makedirs(save_dir, exist_ok=True)
        
        print(f"\n💾 Saving models to {save_dir}...")
        
        # Save individual classifiers
        for name, model in self.trained_models.items():
            filename = os.path.join(save_dir, f'{name}_classifier.pkl')
            joblib.dump(model, filename)
            print(f"✅ Saved {name} classifier")
        
        # Save ensemble
        if hasattr(self, 'ensemble_model'):
            ensemble_filename = os.path.join(save_dir, 'ensemble_classifier.pkl')
            joblib.dump(self.ensemble_model, ensemble_filename)
            print(f"✅ Saved ensemble classifier")
        
        print("💾 All models saved successfully!")
    
    def run_complete_pipeline(self):
        """Run the complete classification pipeline."""
        
        print("🎯 DISTRACTED DRIVER DETECTION - MULTIPLE CLASSIFIERS")
        print("="*60)
        
        # 1. Load data
        X_train, X_test, y_train, y_test = self.load_data()
        
        # 2. Train all classifiers
        self.train_all_classifiers(X_train, y_train)
        
        # 3. Evaluate individual classifiers
        individual_results = self.evaluate_classifiers(X_test, y_test)
        
        # 4. Create and evaluate ensemble
        ensemble = self.create_ensemble(X_train, y_train)
        ensemble_accuracy, ensemble_pred = self.evaluate_ensemble(X_test, y_test)
        
        # 5. Save all models
        self.save_models()
        
        # 6. Summary
        print("\n" + "="*60)
        print("📈 FINAL RESULTS SUMMARY")
        print("="*60)
        
        print("Individual Classifier Accuracies:")
        for name, results in individual_results.items():
            accuracy = results['accuracy']
            print(f"  {name.upper():15}: {accuracy:.4f} ({accuracy*100:.2f}%)")
        
        print(f"\n🎊 ENSEMBLE ACCURACY: {ensemble_accuracy:.4f} ({ensemble_accuracy*100:.2f}%)")
        
        return individual_results, ensemble_accuracy


def main():
    """Main function to run the complete pipeline."""
    
    # Initialize classifier system
    classifier_system = MultipleClassifiers()
    
    # Run complete pipeline
    individual_results, ensemble_accuracy = classifier_system.run_complete_pipeline()
    
    return classifier_system, individual_results, ensemble_accuracy


if __name__ == "__main__":
    classifier_system, individual_results, ensemble_accuracy = main()