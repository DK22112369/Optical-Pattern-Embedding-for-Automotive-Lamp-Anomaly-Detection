import cv2
import numpy as np
import os

img_path = r"C:\Users\kdksg\Documents\AI implement LAB\Optical Pattern Embedding for Automotive Lamp Anomaly Detection\data\Vehicle-Light-Signal-Dataset-master\taillights\otsu\Audi A3 8L (facelift)\1-Audi A3 8L (facelift).jpg"

if os.path.exists(img_path):
    img = cv2.imread(img_path)
    if img is not None:
        print(f"Image: {img_path}")
        print(f"Shape: {img.shape}")
        print(f"Min: {img.min()}, Max: {img.max()}")
        print(f"Unique values: {len(np.unique(img))}")
        if len(np.unique(img)) < 20:
            print(f"Values: {np.unique(img)}")
    else:
        print("Failed to load image.")
else:
    print("File not found.")
