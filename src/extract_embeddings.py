import argparse
import yaml
import os
import torch
import numpy as np
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from src.datasets.lamp_dataset import LampDataset
from src.models.autoencoder import get_model

def extract(config_path):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
        
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    os.makedirs(os.path.join(config['output_dir'], 'embeddings'), exist_ok=True)
    
    transform = transforms.Compose([
        transforms.Resize(tuple(config['data']['image_size'])),
        transforms.ToTensor(),
    ])
    
    # Load all data (train, val, test_normal, test_anomaly)
    modes = ['train', 'val', 'test_normal', 'test_anomaly']
    
    model = get_model(config).to(device)
    model_path = os.path.join(config['output_dir'], 'checkpoints', 'best_model.pth')
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        return
        
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    for mode in modes:
        try:
            dataset = LampDataset(config['data']['data_root'], config, mode=mode, transform=transform)
        except Exception as e:
            print(f"Skipping mode {mode} due to error: {e}")
            continue
            
        if len(dataset) == 0:
            print(f"Skipping mode {mode} (empty dataset)")
            continue

        loader = DataLoader(dataset, batch_size=config['data']['batch_size'], shuffle=False, num_workers=config['data']['num_workers'])
        
        embeddings_list = []
        reconstruction_errors = []
        labels_list = []
        
        print(f"Extracting embeddings for {mode} set...")
        with torch.no_grad():
            for data in tqdm(loader):
                if isinstance(data, (list, tuple)):
                    images, labels = data
                else:
                    images = data
                    labels = torch.zeros(images.size(0)) # Dummy
                
                images = images.to(device)
                output = model(images)
                if len(output) == 4: # VAE: recon, z, mu, logvar
                    reconstruction, embeddings, _, _ = output
                else: # AE/ViT: recon, embedding
                    reconstruction, embeddings = output
                
                # Calculate reconstruction error per image (MSE)
                # Flatten to (B, -1) and mean
                error = torch.mean((images - reconstruction) ** 2, dim=[1, 2, 3])
                
                embeddings_list.append(embeddings.cpu().numpy())
                reconstruction_errors.append(error.cpu().numpy())
                labels_list.append(labels.numpy())
                
        if embeddings_list:
            all_embeddings = np.concatenate(embeddings_list, axis=0)
            all_errors = np.concatenate(reconstruction_errors, axis=0)
            all_labels = np.concatenate(labels_list, axis=0)
            
            np.save(os.path.join(config['output_dir'], 'embeddings', f'{mode}_embeddings.npy'), all_embeddings)
            np.save(os.path.join(config['output_dir'], 'embeddings', f'{mode}_errors.npy'), all_errors)
            np.save(os.path.join(config['output_dir'], 'embeddings', f'{mode}_labels.npy'), all_labels)
            print(f"Saved {mode} embeddings: {all_embeddings.shape}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/ae_baseline.yaml', help='Path to config file')
    args = parser.parse_args()
    
    extract(args.config)
