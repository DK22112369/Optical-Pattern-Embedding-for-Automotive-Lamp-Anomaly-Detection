import os
import yaml
import subprocess
import pandas as pd
import time

def run_ablation():
    base_config_path = 'configs/taillights_ae.yaml'
    with open(base_config_path, 'r') as f:
        base_config = yaml.safe_load(f)
        
    # Define ablation grid
    models = ['ae', 'vae', 'dae', 'vit_ae']
    losses = ['mse', 'center_mse', 'mse+perceptual']
    
    results = []
    
    os.makedirs('results/taillights', exist_ok=True)
    summary_file = 'results/taillights/ablation_summary.csv'
    
    # Reduce epochs for ablation speed
    base_config['train']['epochs'] = 5 
    
    for model_type in models:
        for loss_type in losses:
            print(f"\n>>> Running Ablation: Model={model_type}, Loss={loss_type}")
            
            # Update config
            config = base_config.copy()
            config['model']['type'] = model_type
            config['train']['loss'] = loss_type
            
            # Speed up for ablation
            config['data']['subset_size'] = 2000 # Use 2000 images per model
            config['train']['epochs'] = 3 # Reduced epochs
            
            # Unique output dir
            exp_name = f"{model_type}_{loss_type.replace('+', '_')}"
            config['output_dir'] = f"results/taillights/ablation/{exp_name}"
            
            # Save temp config
            temp_config_path = f"configs/temp_{exp_name}.yaml"
            with open(temp_config_path, 'w') as f:
                yaml.dump(config, f)
                
            # Run pipeline
            env = os.environ.copy()
            env['PYTHONPATH'] = os.getcwd() # Fix ModuleNotFoundError
            
            try:
                # 1. Train
                subprocess.run(['python', 'src/train_ae.py', '--config', temp_config_path], check=True, env=env)
                
                # 2. Extract
                subprocess.run(['python', 'src/extract_embeddings.py', '--config', temp_config_path], check=True, env=env)
                
                # 3. Evaluate
                subprocess.run(['python', 'src/eval_anomaly.py', '--config', temp_config_path], check=True, env=env)
                
                # 4. Parse Results
                summary_path = os.path.join(config['output_dir'], 'summary.txt')
                if os.path.exists(summary_path):
                    metrics = {}
                    with open(summary_path, 'r') as f:
                        for line in f:
                            if ':' in line:
                                key, val = line.strip().split(':', 1)
                                metrics[key.strip()] = float(val.strip())
                                
                    results.append({
                        'Model': model_type,
                        'Loss': loss_type,
                        'ROC_AUC': metrics.get('ROC AUC', 0),
                        'PR_AUC': metrics.get('PR AUC', 0),
                        'F1': metrics.get('F1 Score', 0)
                    })
                    print(f"Result: {results[-1]}")
                else:
                    print("Error: Summary file not found.")
                    
            except subprocess.CalledProcessError as e:
                print(f"Error running ablation {exp_name}: {e}")
            finally:
                if os.path.exists(temp_config_path):
                    os.remove(temp_config_path)
                    
            # Save intermediate results
            df = pd.DataFrame(results)
            df.to_csv(summary_file, index=False)
            
    print(f"\nAblation completed. Results saved to {summary_file}")
    print(df)

if __name__ == "__main__":
    run_ablation()
