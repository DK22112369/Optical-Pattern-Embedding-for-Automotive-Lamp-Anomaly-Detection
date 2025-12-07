import argparse
import torch
import torch.nn as nn
import numpy as np
import os
import yaml
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from tqdm import tqdm
import random

from src.datasets.lamp_dataset import LampDataset
from src.models.autoencoder import get_model

class AdverseWeatherDataset(Dataset):
    def __init__(self, base_dataset, severity=1):
        self.base_dataset = base_dataset
        self.severity = severity
        
    def __len__(self):
        return len(self.base_dataset)
        
    def __getitem__(self, idx):
        image, label = self.base_dataset[idx]
        
        # Apply "Adverse Weather" effects
        # 1. Rain/Fog Blur
        if random.random() > 0.3:
            blur = transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0 * self.severity))
            image = blur(image)
            
        # 2. Low Light / Contrast reduction
        if random.random() > 0.3:
            jitter = transforms.ColorJitter(brightness=0.5 * self.severity, contrast=0.5 * self.severity)
            image = jitter(image)
            
        # 3. Sensor Noise
        if random.random() > 0.3:
            noise = torch.randn_like(image) * 0.1 * self.severity
            image = torch.clamp(image + noise, 0, 1)
            
        return image, label

def evaluate_generalization(config_path, model_path):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
        
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load Model
    model = get_model(config).to(device)
    if not os.path.exists(model_path):
        print(f"Model not found: {model_path}")
        return
        
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    # Prepare Datasets
    # We use the normal test set and anomaly test set, but wrap them with AdverseWeather
    transform = transforms.Compose([
        transforms.Resize(tuple(config['data']['image_size'])),
        transforms.ToTensor(),
    ])
    
    normal_dataset = LampDataset(config['data']['data_root'], config, mode='test_normal', transform=transform)
    anomaly_dataset = LampDataset(config['data']['data_root'], config, mode='test_anomaly', transform=transform)
    
    # Create Weather Variants
    weather_normal = AdverseWeatherDataset(normal_dataset, severity=1.0)
    weather_anomaly = AdverseWeatherDataset(anomaly_dataset, severity=1.0)
    
    # Combine
    full_dataset = torch.utils.data.ConcatDataset([weather_normal, weather_anomaly])
    loader = DataLoader(full_dataset, batch_size=config['data']['batch_size'], shuffle=False, num_workers=2)
    
    print(f"Evaluating on {len(full_dataset)} samples (Adverse Weather Domain)...")
    
    all_errors = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(loader):
            images = images.to(device)
            
            output = model(images)
            if len(output) == 4:
                reconstruction, _, _, _ = output
            else:
                reconstruction, _ = output
                
            error = torch.mean((images - reconstruction) ** 2, dim=[1, 2, 3])
            all_errors.extend(error.cpu().numpy())
            all_labels.extend(labels.numpy())
            
    # Metrics
    auc = roc_auc_score(all_labels, all_errors)
    pr_auc = average_precision_score(all_labels, all_errors)
    
    print(f"\n[Generalization Results]")
    print(f"ROC AUC: {auc:.4f}")
    print(f"PR AUC: {pr_auc:.4f}")
    
    # Save results
    os.makedirs('results/taillights', exist_ok=True)
    with open('results/taillights/generalization_results.csv', 'w') as f:
        f.write("Domain,ROC_AUC,PR_AUC\n")
        f.write(f"Adverse_Weather,{auc:.4f},{pr_auc:.4f}\n")
        
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/taillights_ae.yaml')
    parser.add_argument('--model_path', type=str, required=True)
    args = parser.parse_args()
    
    evaluate_generalization(args.config, args.model_path)
