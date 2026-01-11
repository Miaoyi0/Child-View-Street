# -*- coding: utf-8 -*-
"""
CLIP-based Zero-shot Perception Scoring Script
Function: Evaluates Safety, Interest, Comfort, and Accessibility using Vision-Language Model.
"""
import os
import torch
import pandas as pd
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
from tqdm import tqdm

# ================= CONFIGURATION =================
IMG_DIRS = {
    'adult': r'D:\picture',           # Adult View Images
    'child': r'D:\picture_1m_AI'      # Child View Images
}
OUTPUT_CSV_PATH = r'D:\FINAL_CLIP_SCORES_FULL.csv'
MODEL_ID = "openai/clip-vit-base-patch32"
# =================================================

# Semantic Prompt System
PROMPT_SYSTEM = {
    "safety": {
        "pos": ["A safe street with guardrails and sidewalks."],
        "neg": ["A dangerous street with mixed traffic and no protection."]
    },
    "interest": {
        "pos": ["A colorful street with interesting shops and decorations."],
        "neg": ["A boring, monotonous street with only gray walls."]
    },
    "comfort": {
        "pos": ["A comfortable street shaded by big trees."],
        "neg": ["An uncomfortable street exposed to hot sun."]
    },
    "accessibility": {
        "pos": ["A wide, flat sidewalk easy to walk on."],
        "neg": ["A sidewalk blocked by parked cars and fences."]
    }
}

def calculate_score(img_path, model, processor, device, prompts):
    try:
        image = Image.open(img_path).convert("RGB")
        text_inputs = prompts["pos"] + prompts["neg"]
        
        inputs = processor(
            text=text_inputs, 
            images=image, 
            return_tensors="pt", 
            padding=True
        ).to(device)

        with torch.no_grad():
            outputs = model(**inputs)
            logits_per_image = outputs.logits_per_image
            probs = logits_per_image.softmax(dim=1)
        
        # Score = Positive Probability - Negative Probability
        # Range: -1 to 1
        pos_score = probs[0][0].item()
        neg_score = probs[0][1].item()
        final_score = pos_score - neg_score
        
        return final_score

    except Exception as e:
        print(f"Error processing {img_path}: {e}")
        return None

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading CLIP model on {device}...")
    model = CLIPModel.from_pretrained(MODEL_ID).to(device)
    processor = CLIPProcessor.from_pretrained(MODEL_ID)

    all_results = []
    
    for view_type, dir_path in IMG_DIRS.items():
        if not os.path.exists(dir_path):
            print(f"Warning: Directory not found {dir_path}")
            continue
            
        # Collect images
        image_tasks = []
        for root, dirs, files in os.walk(dir_path):
            for f in files:
                if f.lower().endswith(('.jpg', '.png', '.jpeg')):
                    image_tasks.append(os.path.join(root, f))
        
        # Process
        for img_path in tqdm(image_tasks, desc=f"Processing {view_type}"):
            filename = os.path.basename(img_path)
            row = {
                "filename": filename,
                "filepath": img_path,
                "view_type": view_type
            }
            
            valid_img = True
            for dim, prompts in PROMPT_SYSTEM.items():
                score = calculate_score(img_path, model, processor, device, prompts)
                if score is None:
                    valid_img = False
                    break
                row[f"{dim}_score"] = score
            
            if valid_img:
                all_results.append(row)
                
    if all_results:
        df = pd.DataFrame(all_results)
        df.to_csv(OUTPUT_CSV_PATH, index=False)
        print(f"✅ Processing Complete! Results saved to: {OUTPUT_CSV_PATH}")
    else:
        print("No results generated.")

if __name__ == "__main__":
    main()