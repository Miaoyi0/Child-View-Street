# -*- coding: utf-8 -*-
import os
import cv2
import numpy as np
import torch
from transformers import pipeline
from PIL import Image
import time

# ==============================================================================
# Perception-Augmented Viewpoint Synthesis (PAVS) Algorithm
# Function: Simulates a child's 1m perspective with non-linear vertical tension
# ==============================================================================

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

print("=== Initializing Viewpoint Synthesis Module ===")

device = "cuda" if torch.cuda.is_available() else "cpu"
try:
    # Load Depth Anything Model for depth estimation
    depth_estimator = pipeline(task="depth-estimation", model="LiheYoung/depth-anything-small-hf", device=device)
    print(f"✓ Model loaded successfully! Device: {device.upper()}")
except Exception as e:
    print(f"Model loading failed: {e}")
    exit()

def convert_viewpoint_augmented(image_path, output_path):
    """
    Applies geometric projection and vertical tension compensation.
    """
    try:
        img = cv2.imread(image_path)
        if img is None: return False
        h, w = img.shape[:2]

        # 1. Depth Estimation
        pil_image = Image.open(image_path).convert("RGB")
        depth_result = depth_estimator(pil_image)
        depth_map = np.array(depth_result["depth"])
        depth_map = cv2.resize(depth_map, (w, h))

        # Normalize depth map (0-1)
        depth_norm = (depth_map - depth_map.min()) / (depth_map.max() - depth_map.min() + 1e-8)

        # 2. Pixel Remapping Field Construction
        # Create coordinate grid
        x_grid, y_grid = np.meshgrid(np.arange(w), np.arange(h))
        
        # Parameter Settings (Based on paper calibration)
        # alpha: Geometric parallax coefficient for 0.5m height drop
        # beta: Vertical tension coefficient
        alpha = 30.0  
        beta = 0.15   

        # Calculate Vertical Shift (Delta V)
        # Formula: Delta_V = alpha * (1/Depth) + beta * (1 - y/H)
        inv_depth = 1.0 / (depth_norm + 0.1) 
        vertical_gradient = 1.0 - (y_grid / h) # Top pixels have higher weights
        
        delta_v = (alpha * inv_depth) + (beta * vertical_gradient * h * 0.3)
        
        # Apply remapping
        new_y = y_grid + delta_v
        new_y = np.clip(new_y, 0, h - 1).astype(np.float32)
        
        # Remap image
        result_img = cv2.remap(img, x_grid.astype(np.float32), new_y, cv2.INTER_LINEAR)

        # 3. Post-processing (Crop black borders caused by shift)
        crop_start = int(h * 0.1) 
        final_h = int(h * 0.85)
        result_img = result_img[crop_start:crop_start+final_h, :]

        cv2.imwrite(output_path, result_img)
        return True

    except Exception as e:
        print(f"  [Error] {str(e)}")
        return False

def main():
    # ================= CONFIGURATION =================
    source_dir = r'D:\picture'          # Input: Adult View Images
    target_dir = r'D:\picture_1m_AI'    # Output: Child View Images
    # =================================================
    
    # Clean output directory
    if not os.path.exists(target_dir):
        os.makedirs(target_dir)

    if not os.path.exists(source_dir):
        print(f"Source directory not found: {source_dir}")
        return

    print("-" * 50)
    print(f"Processing started... Output: {target_dir}")
    print("Strategy: Geometric Projection + Vertical Tension Compensation")
    print("-" * 50)

    total = 0
    for root, dirs, files in os.walk(source_dir):
        rel_path = os.path.relpath(root, source_dir)
        dst_folder = os.path.join(target_dir, rel_path) if rel_path != "." else target_dir
        if not os.path.exists(dst_folder): os.makedirs(dst_folder)
            
        images = [f for f in files if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
        
        for i, filename in enumerate(images):
            src_path = os.path.join(root, filename)
            dst_path = os.path.join(dst_folder, filename)
            
            if convert_viewpoint_augmented(src_path, dst_path):
                print(f"[{total+1}] Processed: {filename}")
            else:
                print(f"[{total+1}] Failed: {filename}")
            total += 1

    print("-" * 50)
    print(f"Completed! Total images processed: {total}")

if __name__ == '__main__':
    main()