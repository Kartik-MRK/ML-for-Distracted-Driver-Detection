"""
Debug version of ensemble evaluation to identify problematic files
"""

import os
import pickle
import numpy as np
from tensorflow import keras

def check_model_files():
    """Check each model file individually"""
    
    model_files = {
        'svm': 'models/trained/svm_classifier.pkl',
        'softmax': 'models/trained/softmax_classifier.pkl', 
        'naive_bayes': 'models/trained/naive_bayes_classifier.pkl',
        'decision_tree': 'models/tuned/tuned_decision_tree.pkl',
        'neural_network': 'models/tuned/tuned_neural_network.h5'
    }
    
    print("🔍 DEBUGGING MODEL FILES")
    print("="*50)
    
    for model_name, filepath in model_files.items():
        print(f"\nChecking {model_name}:")
        print(f"  Path: {filepath}")
        
        if os.path.exists(filepath):
            file_size = os.path.getsize(filepath)
            print(f"  ✅ File exists ({file_size:,} bytes)")
            
            try:
                if model_name == 'neural_network':
                    # Test Keras model loading
                    model = keras.models.load_model(filepath)
                    print(f"  ✅ Keras model loaded successfully")
                    print(f"  📊 Input shape: {model.input_shape}")
                    print(f"  📊 Output shape: {model.output_shape}")
                else:
                    # Test pickle loading
                    with open(filepath, 'rb') as f:
                        model = pickle.load(f)
                    print(f"  ✅ Pickle model loaded successfully")
                    print(f"  📊 Model type: {type(model).__name__}")
                    
            except Exception as e:
                print(f"  ❌ Loading failed: {e}")
        else:
            print(f"  ❌ File does not exist!")
    
    # Check scaler
    print(f"\nChecking scaler:")
    scaler_path = 'models/trained/scaler.pkl'
    print(f"  Path: {scaler_path}")
    
    if os.path.exists(scaler_path):
        try:
            with open(scaler_path, 'rb') as f:
                scaler = pickle.load(f)
            print(f"  ✅ Scaler loaded successfully")
            print(f"  📊 Scaler type: {type(scaler).__name__}")
        except Exception as e:
            print(f"  ❌ Scaler loading failed: {e}")
    else:
        print(f"  ⚠️ Scaler file missing - will need to create one")

def check_data_files():
    """Check if preprocessed data exists"""
    print(f"\n🔍 CHECKING DATA FILES")
    print("="*30)
    
    data_path = 'data/processed/preprocessed_data.npz'
    print(f"Data path: {data_path}")
    
    if os.path.exists(data_path):
        try:
            data = np.load(data_path)
            print(f"✅ Data loaded successfully")
            print(f"📊 Keys in file: {list(data.keys())}")
            
            if 'X' in data and 'y' in data:
                X = data['X']
                y = data['y']
                print(f"📊 X shape: {X.shape}")
                print(f"📊 y shape: {y.shape}")
                print(f"📊 Unique classes: {np.unique(y)}")
            else:
                print(f"⚠️ Missing X or y in data file")
                
        except Exception as e:
            print(f"❌ Data loading failed: {e}")
    else:
        print(f"❌ Data file does not exist!")

if __name__ == "__main__":
    check_model_files()
    check_data_files()
    
    print(f"\n🎯 SUMMARY")
    print("="*20)
    print("If any models failed to load, you'll need to retrain them.")
    print("If the scaler is missing, the ensemble can create a new one.")
    print("If data is missing, run the preprocessing script first.")