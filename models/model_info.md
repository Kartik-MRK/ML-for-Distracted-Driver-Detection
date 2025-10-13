# Trained Models Information

## Model Files to Download from Google Colab

Place the following files in the `models/trained/` directory:

### Traditional ML Models (.pkl files)
1. `svm_model.pkl` - Support Vector Machine
2. `softmax_model.pkl` - Softmax Regression (Logistic Regression)
3. `naive_bayes_model.pkl` - Gaussian Naive Bayes
4. `decision_tree_model.pkl` - Decision Tree Classifier
5. `additional_model.pkl` - (Your 5th model - specify which one)

### Deep Learning Model (.h5 file)
6. `neural_network_model.h5` - Two-layer Neural Network

## File Structure Should Look Like:
```
models/
├── trained/
│   ├── svm_model.pkl
│   ├── softmax_model.pkl
│   ├── naive_bayes_model.pkl
│   ├── decision_tree_model.pkl
│   ├── additional_model.pkl
│   └── neural_network_model.h5
└── model_info.md
```

## Download Instructions from Google Colab:
```python
# In Google Colab, run this to download files:
from google.colab import files

# Download each model file
files.download('svm_model.pkl')
files.download('softmax_model.pkl')
files.download('naive_bayes_model.pkl')
files.download('decision_tree_model.pkl')
files.download('additional_model.pkl')
files.download('neural_network_model.h5')
```