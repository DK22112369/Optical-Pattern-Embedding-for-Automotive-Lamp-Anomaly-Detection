import argparse
import os
import sys
import yaml

# Add current directory to path so we can import src
sys.path.append(os.getcwd())

from src.train_ae import train
from src.extract_embeddings import extract
from src.eval_anomaly import evaluate
from src.datasets.lamp_dataset import LampDataset

def sanity_check(config_path):
    print("\n[Step 0/3] Sanity Check...")
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
        
    try:
        dataset = LampDataset(config['data']['data_root'], config, mode='train')
        print(f"Dataset initialized successfully.")
        print(f"Found {len(dataset)} training samples.")
        
        if len(dataset) > 0:
            sample, _ = dataset[0]
            print(f"Sample image shape: {sample.size}")
        else:
            print("WARNING: Dataset is empty!")
            return False
            
    except Exception as e:
        print(f"Sanity check failed: {e}")
        return False
        
    return True

def main():
    parser = argparse.ArgumentParser(description="Run full Optical Pattern Embedding experiment")
    parser.add_argument('--config', type=str, default='configs/ae_baseline.yaml', help='Path to config file')
    parser.add_argument('--skip_train', action='store_true', help='Skip training phase')
    parser.add_argument('--skip_extract', action='store_true', help='Skip embedding extraction phase')
    args = parser.parse_args()
    
    print("==================================================")
    print("Starting Optical Pattern Embedding Experiment")
    print(f"Config: {args.config}")
    print("==================================================")
    
    # 0. Sanity Check
    if not sanity_check(args.config):
        print("Sanity check failed. Aborting.")
        return
        
    # 1. Training
    if not args.skip_train:
        print("\n[Step 1/3] Training Autoencoder...")
        try:
            train(args.config)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"Error during training: {e}")
            return
    else:
        print("\n[Step 1/3] Skipping Training...")
        
    # 2. Extraction
    if not args.skip_extract:
        print("\n[Step 2/3] Extracting Embeddings...")
        try:
            extract(args.config)
        except Exception as e:
            print(f"Error during extraction: {e}")
            return
    else:
        print("\n[Step 2/3] Skipping Extraction...")
        
    # 3. Evaluation
    print("\n[Step 3/3] Evaluating Anomaly Detection...")
    try:
        evaluate(args.config)
    except Exception as e:
        print(f"Error during evaluation: {e}")
        return
        
    print("\n==================================================")
    print("Experiment Completed Successfully!")
    print("Check results/ folder for plots and summary.")
    print("==================================================")

if __name__ == "__main__":
    main()
