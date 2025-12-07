import cv2
import os
import glob

data_root = r"C:\Users\kdksg\Documents\AI implement LAB\Optical Pattern Embedding for Automotive Lamp Anomaly Detection\data"
files = glob.glob(os.path.join(data_root, "**", "mask_*.png"), recursive=True)

if files:
    print(f"Found {len(files)} mask files.")
    img_path = files[0]
    img = cv2.imread(img_path)
    if img is not None:
        print(f"Image: {img_path}")
        print(f"Shape: {img.shape}")
        print(f"Min: {img.min()}, Max: {img.max()}")
    else:
        print("Failed to load image.")
else:
    print("No mask files found.")
