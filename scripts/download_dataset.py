import os
import zipfile
import subprocess
import sys
from pathlib import Path

# Get the project root directory (parent of scripts directory)
script_dir = Path(__file__).parent
project_root = script_dir.parent

# Define the competition name and target directory
competition_name = 'state-farm-distracted-driver-detection'
download_path = project_root / 'data' / 'raw'
dataset_path = download_path / competition_name

# Create the target directory if it doesn't exist
dataset_path.mkdir(parents=True, exist_ok=True)

print(f"Downloading dataset from Kaggle to: {dataset_path}")

# Check if kaggle module is available
try:
    import kaggle
    print("Kaggle module found. Starting download...")
except ImportError:
    print("Error: Kaggle module not found!")
    print("Please install it with: pip install kaggle")
    sys.exit(1)

# Use Kaggle API directly instead of CLI
try:
    from kaggle.api.kaggle_api_extended import KaggleApi
    
    # Initialize the API
    api = KaggleApi()
    api.authenticate()
    
    print(f"Downloading competition files to: {dataset_path}")
    
    # Download competition files
    api.competition_download_files(
        competition=competition_name,
        path=str(dataset_path),
        force=True
    )
    
    print("Download complete.")
    result = type('obj', (object,), {'returncode': 0, 'stdout': 'Download successful', 'stderr': ''})
    
except Exception as e:
    print(f"Error downloading with Kaggle API: {e}")
    print("\nThis might be due to:")
    print("1. Kaggle credentials not configured (~/.kaggle/kaggle.json)")
    print("2. Competition rules not accepted")
    print("3. Invalid API token")
    
    # Try with subprocess as fallback
    try:
        result = subprocess.run([
            sys.executable, '-c', 
            f"from kaggle.api.kaggle_api_extended import KaggleApi; api = KaggleApi(); api.authenticate(); api.competition_download_files('{competition_name}', '{dataset_path}', force=True)"
        ], capture_output=True, text=True)
    except Exception as e2:
        print(f"Fallback method also failed: {e2}")
        sys.exit(1)
    
    if result.returncode != 0:
        print("Error downloading dataset:")
        print("STDOUT:", result.stdout)
        print("STDERR:", result.stderr)
        print("\nPossible solutions:")
        print("1. Make sure you have Kaggle credentials configured")
        print("2. Check if you have accepted the competition rules")
        print("3. Verify your Kaggle API token is valid")
        sys.exit(1)
    else:
        print("Download complete.")
        if result.stdout:
            print("Output:", result.stdout)
            
except Exception as e:
    print(f"Unexpected error: {e}")
    sys.exit(1)

# Find the downloaded zip file
zip_file_name = f"{competition_name}.zip"
zip_file_path = dataset_path / zip_file_name

# Unzip the file
if zip_file_path.exists():
    print(f"Unzipping {zip_file_name}...")
    try:
        with zipfile.ZipFile(zip_file_path, 'r') as zip_ref:
            zip_ref.extractall(dataset_path)
        # Remove the zip file after extraction to save space
        zip_file_path.unlink()
        print("Unzipping complete.")
        
        # List the contents
        print(f"\nDataset extracted to: {dataset_path}")
        print("Contents:")
        for item in dataset_path.iterdir():
            if item.is_dir():
                print(f"  📁 {item.name}/")
            else:
                print(f"  📄 {item.name}")
                
    except zipfile.BadZipFile:
        print(f"Error: {zip_file_name} is corrupted or not a valid zip file")
        sys.exit(1)
    except Exception as e:
        print(f"Error extracting file: {e}")
        sys.exit(1)
else:
    print(f"Error: {zip_file_name} not found in {dataset_path}")
    print("The download may have failed or the file may have a different name.")
    
    # List what files are actually in the directory
    print(f"\nFiles found in {dataset_path}:")
    try:
        for item in dataset_path.iterdir():
            print(f"  - {item.name}")
    except:
        print("  (directory is empty or doesn't exist)")
    sys.exit(1)

print("\n✅ Dataset download and extraction completed successfully!")