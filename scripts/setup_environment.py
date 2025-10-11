"""
Setup Script for ML Distracted Driver Detection Project

This script sets up the environment and installs all required dependencies.

Usage:
    python scripts/setup_environment.py
"""

import subprocess
import sys
import os
from pathlib import Path

def install_package(package):
    """Install a package using pip."""
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        return True
    except subprocess.CalledProcessError:
        return False

def check_kaggle_setup():
    """Check if Kaggle CLI is properly set up."""
    try:
        result = subprocess.run(["kaggle", "--version"], 
                              capture_output=True, text=True)
        if result.returncode == 0:
            print("✅ Kaggle CLI is installed")
            return True
    except FileNotFoundError:
        pass
    
    print("❌ Kaggle CLI not found")
    return False

def setup_kaggle_instructions():
    """Provide instructions for setting up Kaggle."""
    print("\n🔧 Kaggle Setup Instructions:")
    print("=" * 40)
    print("1. Install Kaggle CLI: pip install kaggle")
    print("2. Go to https://www.kaggle.com/account")
    print("3. Click 'Create New API Token'")
    print("4. Download kaggle.json file")
    print("5. Place it in one of these locations:")
    print("   - Windows: C:\\Users\\<username>\\.kaggle\\kaggle.json")
    print("   - Linux/Mac: ~/.kaggle/kaggle.json")
    print("6. Set permissions (Linux/Mac): chmod 600 ~/.kaggle/kaggle.json")

def install_requirements():
    """Install packages from requirements.txt."""
    project_root = Path(__file__).parent.parent
    requirements_file = project_root / "requirements.txt"
    
    if not requirements_file.exists():
        print("❌ requirements.txt not found!")
        return False
    
    print("📦 Installing packages from requirements.txt...")
    try:
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "-r", str(requirements_file)
        ])
        print("✅ All requirements installed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error installing requirements: {e}")
        return False

def create_directories():
    """Create necessary project directories."""
    project_root = Path(__file__).parent.parent
    
    directories = [
        "data/raw",
        "data/processed",
        "data/augmented", 
        "models/checkpoints",
        "models/final",
        "notebooks/plots",
        "notebooks/experiments",
        "logs",
        "results"
    ]
    
    print("📁 Creating project directories...")
    for directory in directories:
        dir_path = project_root / directory
        dir_path.mkdir(parents=True, exist_ok=True)
        print(f"  ✅ {directory}/")

def main():
    """Main setup function."""
    print("🚀 ML Distracted Driver Detection - Environment Setup")
    print("=" * 60)
    
    # Create directories
    create_directories()
    
    # Install requirements
    if not install_requirements():
        print("⚠️  Some packages may not have been installed correctly.")
    
    # Check Kaggle setup
    if not check_kaggle_setup():
        setup_kaggle_instructions()
    
    print("\n🎉 Setup completed!")
    print("\n📍 Next steps:")
    print("1. Set up Kaggle credentials (if not done)")
    print("2. Run: python scripts/download_dataset.py")
    print("3. Run: python scripts/explore_dataset.py")
    print("4. Start building your ML model!")

if __name__ == "__main__":
    main()