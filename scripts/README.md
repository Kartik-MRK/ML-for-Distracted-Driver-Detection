# Scripts Directory

This directory contains utility scripts for the ML Distracted Driver Detection project.

## Available Scripts

### 1. `setup_environment.py`
**Purpose**: Initial project setup and environment configuration
**Usage**: 
```bash
python scripts/setup_environment.py
```
**What it does**:
- Creates necessary project directories
- Installs all required Python packages
- Checks Kaggle CLI setup
- Provides setup instructions

### 2. `download_dataset.py`
**Purpose**: Download and extract the State Farm Distracted Driver Detection dataset
**Prerequisites**: 
- Kaggle CLI installed (`pip install kaggle`)
- Kaggle API credentials configured
**Usage**:
```bash
python scripts/download_dataset.py
```
**What it does**:
- Downloads dataset from Kaggle competition
- Extracts files to `data/raw/` directory
- Provides feedback on download progress

### 3. `explore_dataset.py`
**Purpose**: Explore and analyze the downloaded dataset
**Prerequisites**: Dataset must be downloaded first
**Usage**:
```bash
python scripts/explore_dataset.py
```
**What it does**:
- Analyzes dataset structure
- Shows class distribution
- Analyzes image properties
- Creates visualization plots
- Saves plots to `notebooks/plots/` directory

## Quick Start Guide

1. **First-time setup**:
   ```bash
   python scripts/setup_environment.py
   ```

2. **Configure Kaggle** (if not done):
   - Go to https://www.kaggle.com/account
   - Create new API token
   - Download `kaggle.json`
   - Place in `~/.kaggle/kaggle.json`

3. **Download dataset**:
   ```bash
   python scripts/download_dataset.py
   ```

4. **Explore dataset**:
   ```bash
   python scripts/explore_dataset.py
   ```

## Notes

- All scripts are designed to be run from the project root directory
- Scripts will automatically create necessary directories
- Error handling and user feedback are built into each script
- Scripts use relative paths for cross-platform compatibility