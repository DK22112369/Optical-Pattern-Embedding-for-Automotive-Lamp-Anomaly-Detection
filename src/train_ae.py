import argparse
import yaml
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.utils import save_image
from tqdm import tqdm
import matplotlib.pyplot as plt

from src.datasets.lamp_dataset import LampDataset
from src.models.autoencoder import get_model, VAE
from src.losses import get_loss_function

def train(config_path):
    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
        
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create output directories
    os.makedirs(os.path.join(config['output_dir'], 'checkpoints'), exist_ok=True)
    os.makedirs(os.path.join(config['output_dir'], 'plots'), exist_ok=True)
    
    # Transforms
    transform = transforms.Compose([
        transforms.Resize(tuple(config['data']['image_size'])),
        transforms.ToTensor(),
    ])
    
    # Datasets
    train_dataset = LampDataset(config['data']['data_root'], config, mode='train', transform=transform)
    val_dataset = LampDataset(config['data']['data_root'], config, mode='val', transform=transform)
    
    train_loader = DataLoader(train_dataset, batch_size=config['data']['batch_size'], shuffle=True, num_workers=config['data']['num_workers'])
    val_loader = DataLoader(val_dataset, batch_size=config['data']['batch_size'], shuffle=False, num_workers=config['data']['num_workers'])
    
    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    
    # Model
    model = get_model(config).to(device)
    
    # Loss
    criterion = get_loss_function(config).to(device)
        
    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=float(config['train']['learning_rate']), weight_decay=float(config['train']['weight_decay']))
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=config['train']['scheduler_step_size'], gamma=config['train']['scheduler_gamma'])
    
    # Training Loop
    best_val_loss = float('inf')
    model_type = config['model'].get('type', 'ae').lower()
    is_vae = model_type == 'vae'
    is_dae = model_type == 'dae'
    
    for epoch in range(config['train']['epochs']):
        model.train()
        train_loss = 0.0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config['train']['epochs']}")
        for data in pbar:
            if isinstance(data, (list, tuple)):
                images, _ = data
            else:
                images = data
                
            images = images.to(device)
            
            # DAE: Add noise to input
            model_input = images
            if is_dae:
                noise_factor = 0.1
                model_input = images + noise_factor * torch.randn_like(images)
                model_input = torch.clamp(model_input, 0., 1.)
            
            optimizer.zero_grad()
            
            if is_vae:
                reconstruction, z, mu, logvar = model(model_input)
                # VAE Loss = Recon Loss + KL Divergence
                recon_loss = criterion(reconstruction, images)
                # KL = -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
                kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
                kl_loss /= images.size(0) * images.size(1) * images.size(2) * images.size(3) # Normalize
                loss = recon_loss + 0.00025 * kl_loss # Beta weighting
            else:
                reconstruction, _ = model(model_input)
                loss = criterion(reconstruction, images)
                
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
            
        avg_train_loss = train_loss / len(train_loader)
        scheduler.step()
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for i, data in enumerate(val_loader):
                if isinstance(data, (list, tuple)):
                    images, _ = data
                else:
                    images = data
                    
                images = images.to(device)
                
                if is_vae:
                    reconstruction, z, mu, logvar = model(images)
                    recon_loss = criterion(reconstruction, images)
                    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
                    kl_loss /= images.size(0) * images.size(1) * images.size(2) * images.size(3)
                    loss = recon_loss + 0.00025 * kl_loss
                else:
                    reconstruction, _ = model(images)
                    loss = criterion(reconstruction, images)
                    
                val_loss += loss.item()
                
                # Save sample images
                if i == 0 and (epoch + 1) % config['train']['save_interval'] == 0:
                    comparison = torch.cat([images[:8], reconstruction[:8]])
                    save_image(comparison.cpu(), os.path.join(config['output_dir'], 'plots', f'reconstruction_epoch_{epoch+1}.png'), nrow=8)
                    
        avg_val_loss = val_loss / len(val_loader)
        
        print(f"Epoch {epoch+1}: Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}")
        
        # Checkpoint
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), os.path.join(config['output_dir'], 'checkpoints', 'best_model.pth'))
            print("Saved best model.")
            
        if (epoch + 1) % config['train']['save_interval'] == 0:
             torch.save(model.state_dict(), os.path.join(config['output_dir'], 'checkpoints', f'model_epoch_{epoch+1}.pth'))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/ae_baseline.yaml', help='Path to config file')
    args = parser.parse_args()
    
    train(args.config)
