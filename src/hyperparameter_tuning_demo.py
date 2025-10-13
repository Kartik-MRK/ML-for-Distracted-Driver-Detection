"""
Local Hyperparameter Tuning Demonstration
Shows how hyperparameter tuning would work locally (for educational purposes)

This script demonstrates the concept but uses smaller parameter grids
for faster execution on local machines.

Author: ML Student
Date: October 2025
"""

import numpy as np
import pandas as pd
import pickle
import time
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

class LocalHyperparameterDemo:
    def __init__(self):
        """Initialize local hyperparameter tuning demo"""
        self.results = {}
        self.cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)  # Reduced folds for speed
    
    def load_data(self):
        """Load preprocessed data"""
        print("📊 Loading preprocessed data...")
        
        try:
            data = np.load('data/processed/preprocessed_data.npz')
            X = data['X']
            y = data['y']
            print(f"Data loaded successfully! Shape: {X.shape}")
            
            # Use smaller subset for demo (faster execution)
            from sklearn.model_selection import train_test_split
            X_subset, _, y_subset, _ = train_test_split(
                X, y, train_size=0.1, random_state=42, stratify=y  # Only 10% of data
            )
            
            print(f"Using subset for demo: {X_subset.shape[0]} samples")
            
            # Split subset into train/test
            X_train, X_test, y_train, y_test = train_test_split(
                X_subset, y_subset, test_size=0.3, random_state=42, stratify=y_subset
            )
            
            # Scale features
            self.scaler = StandardScaler()
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
            
            return X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test
            
        except FileNotFoundError:
            print("❌ preprocessed_data.npz not found!")
            print("Please run the data preprocessing script first.")
            return None
    
    def demo_svm_tuning(self, X_train_scaled, y_train):
        """Demonstrate SVM hyperparameter tuning (simplified)"""
        print("\n🔧 Demonstrating SVM hyperparameter tuning...")
        
        # Simplified parameter grid (fewer options for speed)
        param_grid = {
            'C': [0.1, 1, 10],
            'kernel': ['linear', 'rbf'],
            'gamma': ['scale', 0.1, 1]
        }
        
        print(f"Parameter grid: {param_grid}")
        print(f"Total combinations: {len(param_grid['C']) * len(param_grid['kernel']) * len(param_grid['gamma'])}")
        
        svm = SVC(random_state=42)
        
        start_time = time.time()
        grid_search = GridSearchCV(
            svm, param_grid, cv=self.cv, 
            scoring='accuracy', n_jobs=-1, verbose=1
        )
        
        grid_search.fit(X_train_scaled, y_train)
        training_time = time.time() - start_time
        
        self.results['SVM_Demo'] = {
            'best_params': grid_search.best_params_,
            'best_cv_score': grid_search.best_score_,
            'training_time': training_time,
            'total_fits': len(grid_search.cv_results_['params'])
        }
        
        print(f"✅ SVM demo complete!")
        print(f"   Best params: {grid_search.best_params_}")
        print(f"   Best CV score: {grid_search.best_score_:.4f}")
        print(f"   Training time: {training_time:.2f}s")
        print(f"   Models trained: {len(grid_search.cv_results_['params'])}")
        
        return grid_search.best_estimator_
    
    def demo_decision_tree_tuning(self, X_train, y_train):
        """Demonstrate Decision Tree hyperparameter tuning"""
        print("\n🔧 Demonstrating Decision Tree hyperparameter tuning...")
        
        # Simplified parameter grid
        param_grid = {
            'max_depth': [5, 10, 15],
            'min_samples_split': [2, 5, 10],
            'criterion': ['gini', 'entropy']
        }
        
        print(f"Parameter grid: {param_grid}")
        
        dt = DecisionTreeClassifier(random_state=42)
        
        start_time = time.time()
        grid_search = GridSearchCV(
            dt, param_grid, cv=self.cv,
            scoring='accuracy', n_jobs=-1, verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        training_time = time.time() - start_time
        
        self.results['Decision_Tree_Demo'] = {
            'best_params': grid_search.best_params_,
            'best_cv_score': grid_search.best_score_,
            'training_time': training_time,
            'total_fits': len(grid_search.cv_results_['params'])
        }
        
        print(f"✅ Decision Tree demo complete!")
        print(f"   Best params: {grid_search.best_params_}")
        print(f"   Best CV score: {grid_search.best_score_:.4f}")
        print(f"   Training time: {training_time:.2f}s")
        print(f"   Models trained: {len(grid_search.cv_results_['params'])}")
        
        return grid_search.best_estimator_
    
    def demo_logistic_regression_tuning(self, X_train_scaled, y_train):
        """Demonstrate Logistic Regression (Softmax) hyperparameter tuning"""
        print("\n🔧 Demonstrating Logistic Regression hyperparameter tuning...")
        
        # Simplified parameter grid
        param_grid = {
            'C': [0.1, 1, 10],
            'solver': ['liblinear', 'lbfgs'],
            'penalty': ['l1', 'l2']
        }
        
        print(f"Parameter grid: {param_grid}")
        
        lr = LogisticRegression(random_state=42, max_iter=1000, multi_class='ovr')
        
        start_time = time.time()
        grid_search = GridSearchCV(
            lr, param_grid, cv=self.cv,
            scoring='accuracy', n_jobs=-1, verbose=1
        )
        
        grid_search.fit(X_train_scaled, y_train)
        training_time = time.time() - start_time
        
        self.results['Logistic_Regression_Demo'] = {
            'best_params': grid_search.best_params_,
            'best_cv_score': grid_search.best_score_,
            'training_time': training_time,
            'total_fits': len(grid_search.cv_results_['params'])
        }
        
        print(f"✅ Logistic Regression demo complete!")
        print(f"   Best params: {grid_search.best_params_}")
        print(f"   Best CV score: {grid_search.best_score_:.4f}")
        print(f"   Training time: {training_time:.2f}s")
        print(f"   Models trained: {len(grid_search.cv_results_['params'])}")
        
        return grid_search.best_estimator_
    
    def compare_with_baseline(self, X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test):
        """Compare tuned models with baseline models"""
        print("\n📊 Comparing tuned models with baseline models...")
        
        # Baseline models (default parameters)
        baseline_models = {
            'SVM_Baseline': SVC(random_state=42),
            'DT_Baseline': DecisionTreeClassifier(random_state=42),
            'LR_Baseline': LogisticRegression(random_state=42, max_iter=1000, multi_class='ovr')
        }
        
        # Train baseline models
        baseline_results = {}
        baseline_models['SVM_Baseline'].fit(X_train_scaled, y_train)
        baseline_models['DT_Baseline'].fit(X_train, y_train)
        baseline_models['LR_Baseline'].fit(X_train_scaled, y_train)
        
        # Get baseline accuracies
        baseline_results['SVM_Baseline'] = baseline_models['SVM_Baseline'].score(X_test_scaled, y_test)
        baseline_results['DT_Baseline'] = baseline_models['DT_Baseline'].score(X_test, y_test)
        baseline_results['LR_Baseline'] = baseline_models['LR_Baseline'].score(X_test_scaled, y_test)
        
        # Compare with tuned models (you would load tuned models here)
        print("\n📈 COMPARISON RESULTS:")
        print("="*50)
        print(f"{'Model':<25} {'Baseline':<12} {'Tuned':<12} {'Improvement':<12}")
        print("-"*50)
        
        # This is a demonstration - in real scenario, you'd test tuned models
        for model_name in ['SVM', 'Decision_Tree', 'Logistic_Regression']:
            baseline_key = f"{model_name.split('_')[0]}_Baseline"
            if baseline_key.replace('Decision', 'DT').replace('Logistic_Regression', 'LR') in baseline_results:
                baseline_acc = baseline_results[baseline_key.replace('Decision', 'DT').replace('Logistic_Regression', 'LR')]
                tuned_acc = self.results.get(f"{model_name}_Demo", {}).get('best_cv_score', 0)
                improvement = tuned_acc - baseline_acc
                
                print(f"{model_name:<25} {baseline_acc:<12.4f} {tuned_acc:<12.4f} {improvement:<12.4f}")
    
    def visualize_hyperparameter_impact(self):
        """Visualize the impact of hyperparameter tuning"""
        if not self.results:
            print("No results to visualize.")
            return
        
        # Create visualization
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Training times
        models = list(self.results.keys())
        times = [self.results[model]['training_time'] for model in models]
        
        bars1 = ax1.bar(models, times, color='lightblue', alpha=0.8)
        ax1.set_title('Hyperparameter Tuning Time')
        ax1.set_ylabel('Time (seconds)')
        ax1.tick_params(axis='x', rotation=45)
        
        # Add value labels
        for bar, time_val in zip(bars1, times):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{time_val:.1f}s', ha='center', va='bottom')
        
        # CV scores
        cv_scores = [self.results[model]['best_cv_score'] for model in models]
        
        bars2 = ax2.bar(models, cv_scores, color='lightgreen', alpha=0.8)
        ax2.set_title('Best Cross-Validation Scores')
        ax2.set_ylabel('CV Score')
        ax2.set_ylim(0, 1)
        ax2.tick_params(axis='x', rotation=45)
        
        # Add value labels
        for bar, score in zip(bars2, cv_scores):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{score:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.show()
    
    def explain_hyperparameter_concepts(self):
        """Explain hyperparameter tuning concepts"""
        print("\n📚 HYPERPARAMETER TUNING CONCEPTS")
        print("="*60)
        
        concepts = {
            "Grid Search": "Exhaustively searches through all parameter combinations",
            "Random Search": "Randomly samples parameter combinations (faster for large spaces)",
            "Cross-Validation": "Validates model performance on multiple data splits",
            "Overfitting Risk": "Too much tuning can lead to overfitting to validation set",
            "Computational Cost": "Grid search can be exponentially expensive",
            "Stratified CV": "Maintains class distribution in each fold"
        }
        
        for concept, explanation in concepts.items():
            print(f"{concept:20}: {explanation}")
        
        print("\n💡 TIPS FOR EFFECTIVE HYPERPARAMETER TUNING:")
        tips = [
            "Start with coarse grid, then refine around best parameters",
            "Use randomized search for high-dimensional parameter spaces",
            "Always use separate test set for final evaluation",
            "Consider computational budget when designing search",
            "Use early stopping for iterative algorithms",
            "Log all experiments for reproducibility"
        ]
        
        for i, tip in enumerate(tips, 1):
            print(f"{i}. {tip}")

def main():
    """Main demonstration function"""
    print("🎯 Local Hyperparameter Tuning Demonstration")
    print("="*60)
    print("This demo shows hyperparameter tuning concepts using a small data subset.")
    print("For full-scale tuning, use Google Colab with the complete dataset.\n")
    
    # Initialize demo
    demo = LocalHyperparameterDemo()
    
    # Load data
    data_result = demo.load_data()
    if data_result is None:
        return
    
    X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test = data_result
    
    # Run demonstrations
    print("\n🚀 Starting hyperparameter tuning demonstrations...")
    
    try:
        # SVM tuning demo
        demo.demo_svm_tuning(X_train_scaled, y_train)
        
        # Decision Tree tuning demo
        demo.demo_decision_tree_tuning(X_train, y_train)
        
        # Logistic Regression tuning demo
        demo.demo_logistic_regression_tuning(X_train_scaled, y_train)
        
        # Compare with baselines
        demo.compare_with_baseline(X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test)
        
        # Visualize results
        demo.visualize_hyperparameter_impact()
        
        # Explain concepts
        demo.explain_hyperparameter_concepts()
        
        print("\n✅ Hyperparameter tuning demonstration complete!")
        print("\nFor production use:")
        print("1. Upload hyperparameter_tuning_colab.py to Google Colab")
        print("2. Upload your preprocessed_data.npz file")
        print("3. Run the complete tuning process")
        print("4. Download optimized models")
        
    except Exception as e:
        print(f"❌ Error during demonstration: {e}")
        print("This is normal for a demo - the full script should run in Colab.")

if __name__ == "__main__":
    main()