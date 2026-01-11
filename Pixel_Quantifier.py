# -*- coding: utf-8 -*-
"""
Feature Quantification Script
Function: Calculates pixel ratios (GVI, SVF, etc.) from segmentation masks.
"""
import os
import pandas as pd
import numpy as np
from PIL import Image
from tqdm import tqdm

# ================= CONFIGURATION =================
MASK_DIR = r"D:\picture_1m_masks"
OUTPUT_CSV = r"D:\child_view_objective_metrics.csv"
# =================================================

# Cityscapes Color Map
LABEL_MAP = {
    "road": [128, 64, 128], "sidewalk": [244, 35, 232], "building": [70, 70, 70],
    "wall": [102, 102, 156], "fence": [190, 153, 153], "pole": [153, 153, 153],
    "traffic_light": [250, 170, 30], "traffic_sign": [220, 220, 0],
    "vegetation": [107, 142, 35], "terrain": [152, 251, 152], "sky": [70, 130, 180],
    "person": [220, 20, 60], "rider": [255, 0, 0], "car": [0, 0, 142],
    "truck": [0, 0, 70], "bus": [0, 60, 100], "train": [0, 80, 100],
    "motorcycle": [0, 0, 230], "bicycle": [119, 11, 32]
}

def parse_mask(mask_path):
    try:
        img = Image.open(mask_path).convert('RGB')
        arr = np.array(img)
        total_pixels = arr.shape[0] * arr.shape[1]
        
        result = {'filename': os.path.basename(mask_path)}
        
        # Calculate ratio for each category
        for label, color in LABEL_MAP.items():
            # Create boolean mask for specific color
            mask = np.all(arr == color, axis=-1)
            count = np.count_nonzero(mask)
            ratio = count / total_pixels
            result[f"{label}_ratio"] = ratio
            
        return result
    except Exception as e:
        print(f"Error parsing {mask_path}: {e}")
        return None

def main():
    image_paths = []
    print("Scanning mask directory...")
    for root, dirs, files in os.walk(MASK_DIR):
        for f in files:
            if f.lower().endswith(('.png', '.jpg', '.bmp')):
                image_paths.append(os.path.join(root, f))
    
    if not image_paths:
        print("Error: No mask images found!")
        return

    print(f"Found {len(image_paths)} masks. Starting quantification...")
    
    data_list = []
    for path in tqdm(image_paths, desc="Calculating Ratios"):
        row = parse_mask(path)
        if row:
            data_list.append(row)
            
    if data_list:
        df = pd.DataFrame(data_list)
        df.to_csv(OUTPUT_CSV, index=False)
        print(f"✅ Success! Results saved to: {OUTPUT_CSV}")
    else:
        print("Failed to process data.")

if __name__ == "__main__":
    main()