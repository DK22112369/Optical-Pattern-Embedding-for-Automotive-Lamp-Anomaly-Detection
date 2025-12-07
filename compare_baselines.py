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
from src.baselines import Baselines

def compare_baselines(config_path):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
        
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    output_dir = config['output_dir']
    
    # 1. Load Data
    print("Loading Data...")
    transform = transforms.Compose([
        transforms.Resize(tuple(config['data']['image_size'])),
        transforms.ToTensor(),
    ])
    
    train_dataset = LampDataset(config['data']['data_root'], config, mode='train', transform=transform)
    # For baselines, we need "Normal" test data and "Anomaly" test data separately to score
    test_normal_dataset = LampDataset(config['data']['data_root'], config, mode='test_normal', transform=transform)
    test_anomaly_dataset = LampDataset(config['data']['data_root'], config, mode='test_anomaly', transform=transform)
    
    # We need to load all data into memory for sklearn (or batches if too large, but 64x64 is small)
    # 70k images might be large for memory if loaded all at once as float32.
    # 70000 * 64 * 64 * 3 * 4 bytes ~ 3.4 GB. It fits in 16GB RAM.
    # Let's use a subset for baselines if it's too slow.
    MAX_SAMPLES = 2000
    
    def load_subset(dataset, max_samples):
        loader = DataLoader(dataset, batch_size=100, shuffle=True, num_workers=4)
        data_list = []
        count = 0
        for batch in tqdm(loader, desc="Loading Subset"):
            if isinstance(batch, (list, tuple)):
                imgs, _ = batch
            else:
                imgs = batch
            data_list.append(imgs)
            count += imgs.size(0)
            if count >= max_samples:
                break
        return torch.cat(data_list)[:max_samples]

    print("Loading Train Subset...")
    train_imgs = load_subset(train_dataset, MAX_SAMPLES)
    print("Loading Test Normal Subset...")
    test_normal_imgs = load_subset(test_normal_dataset, MAX_SAMPLES // 5)
    print("Loading Test Anomaly Subset...")
    test_anomaly_imgs = load_subset(test_anomaly_dataset, MAX_SAMPLES // 5)
    
    # Combine Test
    test_imgs = torch.cat([test_normal_imgs, test_anomaly_imgs])
    test_labels = np.concatenate([np.zeros(len(test_normal_imgs)), np.ones(len(test_anomaly_imgs))])
    
    # 2. Feature Extraction
    baselines = Baselines(output_dir)
    
    # A. Handcrafted Features
    print("\n[A] Extracting Handcrafted Features...")
    train_feat_hc = baselines.extract_handcrafted_features(train_imgs)
    test_feat_hc = baselines.extract_handcrafted_features(test_imgs)
    
    # B. AE Embeddings
    print("\n[B] Extracting AE Embeddings...")
    model_path = os.path.join(output_dir, 'checkpoints', 'best_model.pth')
    if os.path.exists(model_path):
        model = get_model(config).to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        
        def get_embeddings(images):
            embeds = []
            batch_size = 100
            with torch.no_grad():
                for i in range(0, len(images), batch_size):
                    batch = images[i:i+batch_size].to(device)
                    # Handle VAE return
                    ret = model(batch)
                    if len(ret) == 4: # VAE
                        _, z, _, _ = ret
                    elif len(ret) == 2: # AE/ViT
                        _, z = ret
                    embeds.append(z.cpu().numpy())
            return np.concatenate(embeds)
            
        train_feat_ae = get_embeddings(train_imgs)
        test_feat_ae = get_embeddings(test_imgs)
    else:
        print("Warning: Best model not found. Skipping AE embedding baselines.")
        train_feat_ae = None
        
    # C. Raw Pixels (Flattened)
    print("\n[C] Preparing Raw Pixels...")
    train_feat_raw = train_imgs.view(train_imgs.size(0), -1).numpy()
    test_feat_raw = test_imgs.view(test_imgs.size(0), -1).numpy()
    
    # 3. Run Baselines
    print("\n--- Running Baselines ---")
    
    # 1. OC-SVM on Handcrafted
    baselines.run_ocsvm(train_feat_hc, test_feat_hc, test_labels)
    
    # 2. Isolation Forest on AE Embeddings (if available)
    if train_feat_ae is not None:
        baselines.run_isolation_forest(train_feat_ae, test_feat_ae, test_labels)
        
    # 3. k-NN on Raw Pixels
    # k-NN is slow on high dim, maybe use PCA? Or just run it. 64x64x3 = 12288 dims.
    # Might be too slow for 10k samples. Let's try.
    print("Running k-NN on Raw Pixels (might be slow)...")
    baselines.run_knn(train_feat_raw, test_feat_raw, test_labels, k=5)
    
    print("\nBaseline comparison completed. Results in results/taillights/baselines/results.csv")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/taillights_ae.yaml', help='Path to config file')
    args = parser.parse_args()
    
    compare_baselines(args.config)
