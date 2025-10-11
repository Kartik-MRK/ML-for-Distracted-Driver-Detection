# ML for Distracted Driver Detection

A machine learning project for detecting distracted driving behavior using computer vision and deep learning techniques.

## Project Overview

This project aims to develop a robust machine learning model that can accurately detect various forms of distracted driving behavior from images or video footage.

## Dataset

- Source: [To be specified]
- Classes: [To be defined - e.g., texting, talking on phone, eating, drinking, etc.]
- Size: [To be specified]

## Methodology

- **Data Preprocessing**: Image augmentation, normalization
- **Model Architecture**: CNN-based approach (TensorFlow/PyTorch)
- **Evaluation Metrics**: Accuracy, Precision, Recall, F1-Score

## Project Structure

```
├── data/
│   ├── raw/                    # Raw dataset files
│   ├── processed/              # Preprocessed data
│   └── augmented/              # Augmented training data
├── models/
│   ├── checkpoints/            # Training checkpoints
│   └── final/                  # Final trained models
├── notebooks/                  # Jupyter notebooks for experimentation
│   ├── plots/                  # Generated visualizations
│   └── experiments/            # Experimental notebooks
├── scripts/                    # Utility scripts
│   ├── setup_environment.py    # Environment setup
│   ├── download_dataset.py     # Dataset download
│   ├── explore_dataset.py      # Dataset exploration
│   └── README.md              # Scripts documentation
├── src/                        # Source code modules
│   ├── data_preprocessing.py   # Data preprocessing utilities
│   ├── model_training.py       # Model training pipeline
│   ├── evaluation.py           # Model evaluation
│   └── inference.py            # Model inference
├── logs/                       # Training logs
├── results/                    # Results and outputs
├── requirements.txt            # Python dependencies
└── README.md                   # Project documentation
```

## Requirements

- Python 3.8+
- TensorFlow/PyTorch
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

## Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/Kartik-MRK/ML-for-Distracted-Driver-Detection.git
cd ML-for-Distracted-Driver-Detection
```

### 2. Set Up Environment
```bash
python scripts/setup_environment.py
```

### 3. Configure Kaggle API
- Go to https://www.kaggle.com/account
- Create new API token and download `kaggle.json`
- Place it in `~/.kaggle/kaggle.json` 

### 4. Download Dataset
```bash
python scripts/download_dataset.py
```

### 5. Explore Dataset
```bash
python scripts/explore_dataset.py
```

### 6. Start Development
- Use Jupyter notebooks in `notebooks/` for experimentation
- Implement model training in `src/model_training.py`
- Run preprocessing with `src/data_preprocessing.py`

## Results

[To be updated with model performance and results]

## Contributing

[Guidelines for contributing to the project]

## License

[License information]