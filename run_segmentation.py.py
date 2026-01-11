# -*- coding: utf-8 -*-
"""
High-Precision Semantic Segmentation Script
Model: SegFormer B4 (nvidia/segformer-b4-finetuned-cityscapes-1024-1024)
"""
import os
import time
from PIL import Image
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation

# ================= CONFIGURATION =================
# Input Directory (Child View Images)
SOURCE_DIRECTORY = r"D:\picture_1m_AI"

# Output Directory (Segmentation Masks)
TARGET_DIRECTORY = r"D:\picture_1m_masks"

# Model Checkpoint
MODEL_CHECKPOINT = "nvidia/segformer-b4-finetuned-cityscapes-1024-1024"
# =================================================

# Cityscapes 19-class Palette
CITYSCAPES_PALETTE = [
    [128, 64, 128], [244, 35, 232], [70, 70, 70], [102, 102, 156], 
    [190, 153, 153], [153, 153, 153], [250, 170, 30], [220, 220, 0], 
    [107, 142, 35], [152, 251, 152], [70, 130, 180], [220, 20, 60], 
    [255, 0, 0], [0, 0, 142], [0, 0, 70], [0, 60, 100], 
    [0, 80, 100], [0, 0, 230], [119, 11, 32]
]

def initialize_model():
    print(f"Loading Model: {MODEL_CHECKPOINT}...")
    processor = AutoImageProcessor.from_pretrained(MODEL_CHECKPOINT)
    model = AutoModelForSemanticSegmentation.from_pretrained(MODEL_CHECKPOINT)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    print(f"Model loaded on: {device.upper()}")
    return model, processor, device

def process_image(src_path, dst_path, model, processor, device):
    try:
        image = Image.open(src_path).convert("RGB")
        
        # Inference
        inputs = processor(images=image, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            
        # Upsample to original size
        upsampled_logits = F.interpolate(
            logits,
            size=image.size[::-1],
            mode="bilinear",
            align_corners=False,
        )
        
        # Get segmentation map
        pred_seg = upsampled_logits.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
        
        # Apply Color Palette
        color_seg = np.zeros((pred_seg.shape[0], pred_seg.shape[1], 3), dtype=np.uint8)
        for label, color in enumerate(CITYSCAPES_PALETTE):
            color_seg[pred_seg == label] = color
            
        # Save Result
        img_out = Image.fromarray(color_seg)
        img_out.save(dst_path)
        return True
        
    except Exception as e:
        print(f"Error processing {src_path}: {e}")
        return False

def main():
    if not os.path.exists(SOURCE_DIRECTORY):
        print(f"Error: Source directory not found {SOURCE_DIRECTORY}")
        return
        
    model, processor, device = initialize_model()

    # Scan files
    tasks = []
    for root, dirs, files in os.walk(SOURCE_DIRECTORY):
        for f in files:
            if f.lower().endswith(('.jpg', '.png', '.jpeg')):
                src = os.path.join(root, f)
                rel = os.path.relpath(root, SOURCE_DIRECTORY)
                dst_dir = os.path.join(TARGET_DIRECTORY, rel)
                dst = os.path.join(dst_dir, f.rsplit('.', 1)[0] + '.png')
                tasks.append((src, dst, dst_dir))

    print(f"Total images to process: {len(tasks)}")
    
    for i, (src, dst, dst_dir) in enumerate(tasks, 1):
        if not os.path.exists(dst_dir): os.makedirs(dst_dir)
        print(f"[{i}/{len(tasks)}] Processing: {os.path.basename(src)} ... ", end="")
        
        if process_image(src, dst, model, processor, device):
            print("Done")
        else:
            print("Failed")

if __name__ == "__main__":
    main()