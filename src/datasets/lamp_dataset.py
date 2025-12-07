import os
import glob
import cv2
import torch
from torch.utils.data import Dataset
import numpy as np
from torchvision import transforms
from PIL import Image, ImageOps, ImageEnhance
import random

class LampDataset(Dataset):
    def __init__(self, data_root, config, mode='train', transform=None):
        """
        Args:
            data_root (str): Root directory containing datasets.
            config (dict): Configuration dictionary.
            mode (str): 'train', 'val', 'test_normal', 'test_anomaly'.
            transform (callable, optional): Optional transform to be applied on a sample.
        """
        self.data_root = data_root
        self.config = config
        self.mode = mode
        self.transform = transform
        
        # Load all image paths
        self.image_paths = self._load_image_paths()
        
        # Split logic
        # We want to use most data for training (Normal)
        # And reserve some for validation/testing
        # For 'test_anomaly', we will use the test set but apply augmentations
        
        total_images = len(self.image_paths)
        if total_images == 0:
            print(f"Warning: No images found in {self.data_root}")
            
        # Deterministic split
        np.random.seed(config['train']['seed'])
        indices = np.random.permutation(total_images)
        train_idx = int(total_images * 0.8)
        val_idx = int(total_images * 0.9)
        
        if self.mode == 'train':
            self.indices = indices[:train_idx]
        elif self.mode == 'val':
            self.indices = indices[train_idx:val_idx]
        else: # test_normal or test_anomaly
            self.indices = indices[val_idx:]
            
        # Optional: Subset for debugging/ablation speed
        if 'subset_size' in config['data'] and config['data']['subset_size'] is not None:
            subset_size = config['data']['subset_size']
            if len(self.indices) > subset_size:
                # Deterministic subset
                np.random.seed(42)
                self.indices = np.random.choice(self.indices, subset_size, replace=False)
                print(f"[{mode}] Using subset of {len(self.indices)} images.")

    def _load_image_paths(self):
        # Recursively find all images
        # Prioritize VLS folders if they exist, otherwise search everything
        # We look for common image extensions
        extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
        image_paths = []
        
        # If dataset_name is specified and exists as a subfolder, restrict search
        dataset_name = self.config['data'].get('dataset_name', '')
        search_root = self.data_root
        if dataset_name and os.path.exists(os.path.join(self.data_root, dataset_name)):
             search_root = os.path.join(self.data_root, dataset_name)
        
        print(f"Searching for images in: {search_root}")
        
        for ext in extensions:
            found = glob.glob(os.path.join(search_root, '**', ext), recursive=True)
            image_paths.extend(found)
            
        # Filter out masks unless explicitly allowed (default: ignore)
        # The user said "completely ignores the old segmentation masks (mask_*.png)"
        image_paths = [p for p in image_paths if 'mask_' not in os.path.basename(p)]
        
        print(f"Found {len(image_paths)} images (excluding masks).")
        return sorted(image_paths)

    def __len__(self):
        return len(self.indices)

    def _synthesize_anomaly(self, image):
        # Apply random strong augmentations to simulate anomalies
        # 1. Brightness/Contrast (Aging, electrical fault)
        if random.random() > 0.5:
            enhancer = ImageEnhance.Brightness(image)
            factor = random.choice([0.2, 0.3, 2.5, 3.0]) # Very dark or very bright
            image = enhancer.enhance(factor)
            
        # 2. Occlusion (Broken lamp, dirt)
        if random.random() > 0.5:
            w, h = image.size
            # Random black rectangle
            x = random.randint(0, w//2)
            y = random.randint(0, h//2)
            rw = random.randint(w//4, w//2)
            rh = random.randint(h//4, h//2)
            draw = Image.new('RGB', (rw, rh), (0, 0, 0))
            image.paste(draw, (x, y))
            
        # 3. Color Jitter (Wrong bulb, tint)
        if random.random() > 0.5:
            enhancer = ImageEnhance.Color(image)
            image = enhancer.enhance(random.choice([0.0, 5.0])) # Grayscale or oversaturated
            
        return image

    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        img_path = self.image_paths[real_idx]
        
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            # Return a random other image
            return self.__getitem__(random.randint(0, len(self)-1))
        
        # Resize first to standard size
        target_size = tuple(self.config['data']['image_size'])
        image = image.resize(target_size)
        
        # Training Augmentations (only for train mode)
        if self.mode == 'train':
            # Random Horizontal Flip
            if random.random() > 0.5:
                image = ImageOps.mirror(image)
            
            # Small Brightness Change
            if random.random() > 0.5:
                enhancer = ImageEnhance.Brightness(image)
                factor = random.uniform(0.8, 1.2)
                image = enhancer.enhance(factor)
        
        # Synthetic Anomaly Generation (only for test_anomaly)
        is_anomaly = 0
        if self.mode == 'test_anomaly':
            image = self._synthesize_anomaly(image)
            is_anomaly = 1
            
        if self.transform:
            image = self.transform(image)
            
        return image, is_anomaly

if __name__ == "__main__":
    # Test
    pass

