#  File: tune_decision_tree.py
#  Location: E:/scripts/
#  -------------------------------------------------------------

import numpy as np
import pandas as pd
import time
import pickle
from pathlib import Path

# Scikit-learn imports
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report

def tune_local_decision_tree():
    """
    Loads data, tunes a Decision Tree model, and saves the result.
    """
    print("🎯 Starting Decision Tree Hyperparameter Tuning on Local Machine")
    print("="*60)

    # --- 1. Find Project Directories ---
    # This automatically finds the correct paths based on the script's location
    try:
        script_path = Path(__file__).resolve()
        project_root = script_path.parent.parent
    except NameError:
        # Fallback for interactive environments like Jupyter
        project_root = Path().resolve()
    
    data_path = project_root / 'data' / 'processed' / 'preprocessed_data.npz'
    models_dir = project_root / 'models' / 'tuned'
    models_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Project Root: {project_root}")
    print(f"Data Path: {data_path}")
    print(f"Models will be saved to: {models_dir}")

    # --- 2. Load and Split Data ---
    print("\n📊 Loading preprocessed data...")
    try:
        data = np.load(data_path)
        X = data['X']
        y = data['y']
        print(f"Data loaded successfully! Shape: {X.shape}")
    except FileNotFoundError:
        print(f"❌ ERROR: Data file not found at {data_path}")
        print("Please ensure 'preprocessed_data.npz' exists in the 'data/processed' folder.")
        return

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Training set: {X_train.shape[0]} samples | Test set: {X_test.shape[0]} samples")

    # --- 3. Tune the Decision Tree ---
    print("\n🔧 Tuning Decision Tree hyperparameters...")
    # MODIFIED: Removed 'None' from max_depth to prevent extremely long runtimes
    param_grid = {
        'max_depth': [10, 20, 30],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'criterion': ['gini', 'entropy']
    }
    dt = DecisionTreeClassifier(random_state=42)
    
    # n_iter=25 is a good balance for speed.
    # n_jobs=4 is a good setting for your local i5 CPU.
    random_search = RandomizedSearchCV(
        dt, param_grid, cv=StratifiedKFold(n_splits=5), 
        n_iter=25, 
        scoring='accuracy', 
        n_jobs=4,
        verbose=2, 
        random_state=42
    )
    
    start_time = time.time()
    # Note: Decision Trees do not require feature scaling
    random_search.fit(X_train, y_train)
    training_time = time.time() - start_time
    
    print(f"\n🎉 Tuning complete in {training_time/60:.1f} minutes.")
    
    # --- 4. Evaluate and Save the Best Model ---
    best_dt = random_search.best_estimator_
    print("\n📋 Best Model Parameters:")
    print(random_search.best_params_)
    
    print("\n📊 Evaluating best model on the test set...")
    y_pred = best_dt.predict(X_test)
    test_accuracy = best_dt.score(X_test, y_test)
    
    print(f"✅ Best Decision Tree Test Accuracy: {test_accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=[f'Class_{i}' for i in range(10)]))
    
    # Save the model
    model_save_path = models_dir / 'tuned_decision_tree.pkl'
    with open(model_save_path, 'wb') as f:
        pickle.dump(best_dt, f)
    
    print(f"\n💾 Best Decision Tree model saved to: {model_save_path}")

if __name__ == '__main__':
    tune_local_decision_tree()