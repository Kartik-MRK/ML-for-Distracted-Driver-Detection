#  File: tune_naive_bayes.py
#  Location: E:/scripts/
#  -------------------------------------------------------------

import numpy as np
import time
import pickle
from pathlib import Path

# Scikit-learn imports
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report

def tune_local_nb():
    """
    Loads data, tunes a Naive Bayes model, and saves the result.
    """
    print("🎯 Starting Naive Bayes Tuning on Local Machine")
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

    # --- 3. Scale Data ---
    print("\n⚖️ Scaling data for Naive Bayes...")
    # Note: Naive Bayes doesn't typically require scaling, but we'll do it for consistency
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("✅ Data scaling completed")

    # --- 4. Tune Naive Bayes ---
    print("\n🔧 Tuning Naive Bayes hyperparameters...")
    # Expanded parameter grid for better tuning
    param_grid = {
        'var_smoothing': np.logspace(0, -9, num=20)  # From 1e0 to 1e-9
    }
    
    print(f"Parameter grid: var_smoothing values from {param_grid['var_smoothing'][0]:.1e} to {param_grid['var_smoothing'][-1]:.1e}")
    print(f"Total combinations to test: {len(param_grid['var_smoothing'])}")
    
    nb = GaussianNB()
    grid_search = GridSearchCV(
        nb, param_grid, cv=StratifiedKFold(n_splits=5),
        scoring='accuracy', n_jobs=5, verbose=2
    )
    
    start_time = time.time()
    grid_search.fit(X_train_scaled, y_train)
    training_time = time.time() - start_time
    
    print(f"\n🎉 Tuning complete in {training_time/60:.1f} minutes.")
    
    # --- 5. Evaluate and Save ---
    best_nb = grid_search.best_estimator_
    print("\n📋 Best Model Parameters:")
    print(grid_search.best_params_)
    
    print(f"\n📊 Best CV Score: {grid_search.best_score_:.4f}")
    
    print("\n📊 Evaluating best model on the test set...")
    y_pred = best_nb.predict(X_test_scaled)
    test_accuracy = best_nb.score(X_test_scaled, y_test)
    
    print(f"✅ Best Naive Bayes Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=[f'Class_{i}' for i in range(10)]))
    
    # Save the model and scaler
    model_save_path = models_dir / 'tuned_naive_bayes.pkl'
    scaler_save_path = models_dir / 'tuned_naive_bayes_scaler.pkl'
    
    with open(model_save_path, 'wb') as f:
        pickle.dump(best_nb, f)
    
    with open(scaler_save_path, 'wb') as f:
        pickle.dump(scaler, f)
    
    print(f"\n💾 Best Naive Bayes model saved to: {model_save_path}")
    print(f"💾 Naive Bayes scaler saved to: {scaler_save_path}")
    
    # Return results for comparison
    return {
        'model_type': 'Naive Bayes (Gaussian)',
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'test_accuracy': test_accuracy,
        'training_time_minutes': training_time / 60
    }

if __name__ == '__main__':
    results = tune_local_nb()
    if results:
        print(f"\n🎯 FINAL NAIVE BAYES RESULTS:")
        print(f"   Model Type: {results['model_type']}")
        print(f"   Best Parameters: {results['best_params']}")
        print(f"   CV Score: {results['cv_score']:.4f}")
        print(f"   Test Accuracy: {results['test_accuracy']:.4f}")
        print(f"   Training Time: {results['training_time_minutes']:.1f} minutes")