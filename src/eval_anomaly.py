import argparse
import yaml
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, precision_recall_curve, f1_score
from sklearn.manifold import TSNE
# UMAP is optional, fallback to TSNE if not installed
try:
    import umap
except ImportError:
    umap = None

def evaluate(config_path):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
        
    output_dir = config['output_dir']
    
    # Load errors
    try:
        train_errors = np.load(os.path.join(output_dir, 'embeddings', 'train_errors.npy'))
        val_errors = np.load(os.path.join(output_dir, 'embeddings', 'val_errors.npy'))
        
        test_normal_errors = np.load(os.path.join(output_dir, 'embeddings', 'test_normal_errors.npy'))
        test_anomaly_errors = np.load(os.path.join(output_dir, 'embeddings', 'test_anomaly_errors.npy'))
        
        train_embeds = np.load(os.path.join(output_dir, 'embeddings', 'train_embeddings.npy'))
        test_normal_embeds = np.load(os.path.join(output_dir, 'embeddings', 'test_normal_embeddings.npy'))
        test_anomaly_embeds = np.load(os.path.join(output_dir, 'embeddings', 'test_anomaly_embeddings.npy'))
    except FileNotFoundError:
        print("Error: Embeddings or errors not found. Run extract_embeddings.py first.")
        return

    # Determine threshold from validation set (normal data)
    threshold = np.percentile(val_errors, config['anomaly_eval']['threshold_percentile'])
    print(f"Anomaly Threshold (from Val): {threshold:.6f}")
    
    # Combine Test Data for Metrics
    y_true = np.concatenate([np.zeros(len(test_normal_errors)), np.ones(len(test_anomaly_errors))])
    y_scores = np.concatenate([test_normal_errors, test_anomaly_errors])
    
    # Metrics
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)
    
    precision, recall, _ = precision_recall_curve(y_true, y_scores)
    pr_auc = auc(recall, precision)
    
    # F1 at threshold
    y_pred = (y_scores > threshold).astype(int)
    f1 = f1_score(y_true, y_pred)
    
    print(f"ROC AUC: {roc_auc:.4f}")
    print(f"PR AUC: {pr_auc:.4f}")
    print(f"F1 Score (at threshold): {f1:.4f}")
    
    # Plot Error Distribution
    plt.figure(figsize=(10, 6))
    plt.hist(test_normal_errors, bins=50, alpha=0.5, label='Test Normal', density=True, color='green')
    plt.hist(test_anomaly_errors, bins=50, alpha=0.5, label='Test Anomaly', density=True, color='red')
    plt.axvline(threshold, color='black', linestyle='--', label='Threshold')
    plt.title('Reconstruction Error Distribution')
    plt.legend()
    plt.savefig(os.path.join(output_dir, 'plots', 'error_distribution.png'))
    plt.close()
    
    # Visualization of Embeddings (t-SNE)
    print("Computing t-SNE...")
    # Subsample for speed/clarity
    n_normal = min(500, len(test_normal_embeds))
    n_anomaly = min(500, len(test_anomaly_embeds))
    
    idx_norm = np.random.choice(len(test_normal_embeds), n_normal, replace=False)
    idx_anom = np.random.choice(len(test_anomaly_embeds), n_anomaly, replace=False)
    
    subset_normal = test_normal_embeds[idx_norm]
    subset_anomaly = test_anomaly_embeds[idx_anom]
    
    combined = np.concatenate([subset_normal, subset_anomaly], axis=0)
    labels = np.concatenate([np.zeros(n_normal), np.ones(n_anomaly)])
    
    tsne = TSNE(n_components=2, random_state=42)
    reduced = tsne.fit_transform(combined)
    
    plt.figure(figsize=(10, 8))
    plt.scatter(reduced[labels==0, 0], reduced[labels==0, 1], c='green', alpha=0.5, label='Normal')
    plt.scatter(reduced[labels==1, 0], reduced[labels==1, 1], c='red', alpha=0.5, label='Anomaly')
    plt.title(f't-SNE of Embeddings (AUC={roc_auc:.2f})')
    plt.legend()
    plt.savefig(os.path.join(output_dir, 'plots', 'tsne_embeddings.png'))
    plt.close()
    
    # Save summary
    with open(os.path.join(output_dir, 'summary.txt'), 'w') as f:
        f.write(f"Anomaly Threshold: {threshold}\n")
        f.write(f"ROC AUC: {roc_auc:.4f}\n")
        f.write(f"PR AUC: {pr_auc:.4f}\n")
        f.write(f"F1 Score: {f1:.4f}\n")
        f.write(f"Normal Samples: {len(test_normal_errors)}\n")
        f.write(f"Anomaly Samples: {len(test_anomaly_errors)}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/ae_baseline.yaml', help='Path to config file')
    args = parser.parse_args()
    
    evaluate(args.config)
