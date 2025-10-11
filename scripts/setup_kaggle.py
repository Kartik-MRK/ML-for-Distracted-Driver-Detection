"""
Kaggle Setup Helper

This script helps you set up Kaggle API credentials properly.
"""

import os
import json
from pathlib import Path

def check_kaggle_credentials():
    """Check if Kaggle credentials exist and are valid."""
    
    # Check different possible locations for kaggle.json
    possible_paths = [
        Path.home() / '.kaggle' / 'kaggle.json',
        Path(os.environ.get('KAGGLE_CONFIG_DIR', '')) / 'kaggle.json' if os.environ.get('KAGGLE_CONFIG_DIR') else None,
        Path('./kaggle.json')  # Current directory
    ]
    
    kaggle_json_path = None
    for path in possible_paths:
        if path and path.exists():
            kaggle_json_path = path
            break
    
    if kaggle_json_path:
        print(f"✅ Kaggle credentials found at: {kaggle_json_path}")
        
        # Try to load and validate
        try:
            with open(kaggle_json_path, 'r') as f:
                credentials = json.load(f)
                
            if 'username' in credentials and 'key' in credentials:
                print(f"✅ Credentials valid for user: {credentials['username']}")
                return True
            else:
                print("❌ Invalid credentials format")
                return False
                
        except Exception as e:
            print(f"❌ Error reading credentials: {e}")
            return False
    else:
        print("❌ Kaggle credentials not found!")
        return False

def setup_instructions():
    """Provide detailed setup instructions."""
    
    print("\n🔧 Kaggle API Setup Instructions:")
    print("=" * 50)
    print("1. Go to https://www.kaggle.com/account")
    print("2. Scroll down to 'API' section")
    print("3. Click 'Create New API Token'")
    print("4. This downloads 'kaggle.json' file")
    print("5. Place kaggle.json in one of these locations:")
    
    kaggle_dir = Path.home() / '.kaggle'
    print(f"   - {kaggle_dir} (recommended)")
    print(f"   - Current directory: {Path.cwd()}")
    
    print("\n6. Set proper permissions (if on Unix/Linux/Mac):")
    print("   chmod 600 ~/.kaggle/kaggle.json")
    
    print("\n7. Accept competition rules:")
    print("   - Go to: https://www.kaggle.com/competitions/state-farm-distracted-driver-detection")
    print("   - Click 'Join Competition' or 'I Understand and Accept'")
    print("   - This is REQUIRED before you can download the data")

def create_kaggle_dir():
    """Create .kaggle directory if it doesn't exist."""
    kaggle_dir = Path.home() / '.kaggle'
    if not kaggle_dir.exists():
        kaggle_dir.mkdir(parents=True, exist_ok=True)
        print(f"✅ Created directory: {kaggle_dir}")
        return kaggle_dir
    else:
        print(f"✅ Directory already exists: {kaggle_dir}")
        return kaggle_dir

def main():
    """Main setup function."""
    print("🚀 Kaggle API Setup Helper")
    print("=" * 30)
    
    # Check current status
    if check_kaggle_credentials():
        print("\n🎉 Kaggle is already set up!")
        print("If you're still getting errors, make sure you've accepted the competition rules:")
        print("https://www.kaggle.com/competitions/state-farm-distracted-driver-detection")
        return
    
    # Create .kaggle directory
    kaggle_dir = create_kaggle_dir()
    
    # Provide setup instructions
    setup_instructions()
    
    print(f"\n📁 After downloading kaggle.json, place it here:")
    print(f"   {kaggle_dir / 'kaggle.json'}")
    
    print(f"\n🔄 Then run this script again to verify setup")

if __name__ == "__main__":
    main()