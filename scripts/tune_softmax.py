#  File: tune_softmax.py
#  Location: E:/scripts/
#  -------------------------------------------------------------

import numpy as np
import time
import pickle
from pathlib import Path
from tqdm import tqdm

# Scikit-learn imports
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report

def tune_local_softmax():
    """
    Loads data, tunes a Softmax Regression model, and saves the result.
    """
    print("🎯 Starting Softmax Regression Tuning on Local Machine")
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
    print("\n⚖️ Scaling data for Softmax Regression...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("✅ Data scaling completed")

    # --- 4. Tune Softmax ---
    print("\n🔧 Tuning Softmax hyperparameters...")
    param_grid = {
        'C': [0.1, 1, 10],
        'solver': ['liblinear'],
        'penalty': ['l2']  # Added L1 penalty for feature selection
    }
    
    print(f"Parameter grid: {param_grid}")
    total_combinations = len(param_grid['C']) * len(param_grid['solver']) * len(param_grid['penalty'])
    print(f"Total parameter combinations: {total_combinations}")
    print("Using RandomizedSearchCV with 20 iterations for efficiency")
    
    # Remove deprecated multi_class parameter - LogisticRegression uses 'ovr' by default for multi-class
    lr = LogisticRegression(random_state=42, max_iter=1000)
    
    # Custom progress bar class for RandomizedSearchCV
    class ProgressRandomizedSearchCV(RandomizedSearchCV):
        def _run_search(self, evaluate_candidates):
            """Add progress bar to RandomizedSearchCV"""
            with tqdm(total=self.n_iter, desc="Hyperparameter Search", unit="combo") as pbar:
                def evaluate_candidates_with_progress(candidates):
                    results = evaluate_candidates(candidates)
                    pbar.update(len(candidates))
                    return results
                super()._run_search(evaluate_candidates_with_progress)
    
    random_search = ProgressRandomizedSearchCV(
        lr, param_grid, cv=StratifiedKFold(n_splits=3),
        n_iter=20, scoring='accuracy', n_jobs=4, verbose=2, random_state=42
    )
    
    start_time = time.time()
    random_search.fit(X_train_scaled, y_train)
    training_time = time.time() - start_time
    
    print(f"\n🎉 Tuning complete in {training_time/60:.1f} minutes.")
    
    # --- 5. Evaluate and Save ---
    best_lr = random_search.best_estimator_
    print("\n📋 Best Model Parameters:")
    print(random_search.best_params_)
    
    print(f"\n📊 Best CV Score: {random_search.best_score_:.4f}")
    
    print("\n📊 Evaluating best model on the test set...")
    y_pred = best_lr.predict(X_test_scaled)
    test_accuracy = best_lr.score(X_test_scaled, y_test)
    
    print(f"✅ Best Softmax Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=[f'Class_{i}' for i in range(10)]))
    
    # Save the model and scaler
    model_save_path = models_dir / 'tuned_softmax.pkl'
    scaler_save_path = models_dir / 'tuned_softmax_scaler.pkl'
    
    with open(model_save_path, 'wb') as f:
        pickle.dump(best_lr, f)
    
    with open(scaler_save_path, 'wb') as f:
        pickle.dump(scaler, f)
    
    print(f"\n💾 Best Softmax model saved to: {model_save_path}")
    print(f"💾 Softmax scaler saved to: {scaler_save_path}")
    
    # Return results for comparison
    return {
        'model_type': 'Softmax Regression',
        'best_params': random_search.best_params_,
        'cv_score': random_search.best_score_,
        'test_accuracy': test_accuracy,
        'training_time_minutes': training_time / 60
    }

if __name__ == '__main__':
    results = tune_local_softmax()
    if results:
        print(f"\n🎯 FINAL SOFTMAX RESULTS:")
        print(f"   Model Type: {results['model_type']}")
        print(f"   Best Parameters: {results['best_params']}")
        print(f"   CV Score: {results['cv_score']:.4f}")
        print(f"   Test Accuracy: {results['test_accuracy']:.4f}")
        print(f"   Training Time: {results['training_time_minutes']:.1f} minutes")