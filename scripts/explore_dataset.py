import os
import pandas as pd
import matplotlib.pyplot as plt
import cv2
from pathlib import Path

# Get the project root directory (parent of scripts directory)
script_dir = Path(__file__).parent
project_root = script_dir.parent

# Path to the training images and the CSV file
dataset_path = project_root / 'data'
train_img_dir = dataset_path / 'state-farm-distracted-driver-detection' / 'imgs' / 'train'
driver_list_path = dataset_path / 'driver_imgs_list.csv'

# Load the driver image list
df = pd.read_csv(driver_list_path)

# Get a unique image for each class
class_samples = df.groupby('classname').first().reset_index()

# Define class descriptions for plotting
class_descriptions = {
    'c0': 'c0: Safe Driving', 'c1': 'c1: Texting - Right',
    'c2': 'c2: Talking on Phone - Right', 'c3': 'c3: Texting - Left',
    'c4': 'c4: Talking on Phone - Left', 'c5': 'c5: Operating Radio',
    'c6': 'c6: Drinking', 'c7': 'c7: Reaching Behind',
    'c8': 'c8: Hair and Makeup', 'c9': 'c9: Talking to Passenger'
}

# Plot the sample images
fig, axes = plt.subplots(2, 5, figsize=(20, 8))
axes = axes.flatten()

for i, row in class_samples.iterrows():
    img_path = train_img_dir / row['classname'] / row['img']
    
    if img_path.exists():
        image = cv2.imread(str(img_path))
        if image is not None:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) # Convert for matplotlib
            
            axes[i].imshow(image)
            axes[i].set_title(class_descriptions[row['classname']])
            axes[i].axis('off')
        else:
            axes[i].text(0.5, 0.5, 'Image not found', ha='center', va='center', transform=axes[i].transAxes)
            axes[i].set_title(class_descriptions[row['classname']])
            axes[i].axis('off')
    else:
        axes[i].text(0.5, 0.5, 'Path not found', ha='center', va='center', transform=axes[i].transAxes)
        axes[i].set_title(class_descriptions[row['classname']])
        axes[i].axis('off')

plt.tight_layout()
plt.show()