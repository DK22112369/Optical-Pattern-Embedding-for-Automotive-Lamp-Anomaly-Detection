import numpy as np
import cv2
from sklearn.svm import OneClassSVM
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, f1_score
from tqdm import tqdm
import os

class Baselines:
    def __init__(self, output_dir):
        self.output_dir = output_dir
        os.makedirs(os.path.join(output_dir, 'baselines'), exist_ok=True)
        
    def extract_handcrafted_features(self, images):
        # images: (N, C, H, W) tensor or numpy, assumed normalized [0,1]
        # Convert to numpy 0-255 uint8
        if hasattr(images, 'cpu'):
            images = images.cpu().numpy()
        
        features = []
        for img in tqdm(images, desc="Extracting Handcrafted Features"):
            # (C, H, W) -> (H, W, C)
            img_np = (np.transpose(img, (1, 2, 0)) * 255).astype(np.uint8)
            gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
            
            # 1. Color Statistics (Mean, Std per channel)
            mean_color = np.mean(img_np, axis=(0, 1))
            std_color = np.std(img_np, axis=(0, 1))
            
            # 2. Histogram (Grayscale)
            hist = cv2.calcHist([gray], [0], None, [16], [0, 256]).flatten()
            hist /= hist.sum() + 1e-6
            
            # 3. Edges (Canny) - measure complexity
            edges = cv2.Canny(gray, 100, 200)
            edge_density = np.mean(edges) / 255.0
            
            feat = np.concatenate([mean_color, std_color, hist, [edge_density]])
            features.append(feat)
            
        return np.array(features)

    def run_ocsvm(self, train_features, test_features, test_labels):
        print("Running One-Class SVM...")
        clf = OneClassSVM(gamma='auto', nu=0.05) # nu is approx anomaly ratio
        clf.fit(train_features)
        
        # decision_function returns signed distance to separating hyperplane.
        # Positive for inliers, negative for outliers.
        # We want anomaly score: higher = more anomalous.
        # So we take -score.
        scores = -clf.decision_function(test_features)
        
        self._evaluate("OC-SVM", scores, test_labels)
        
    def run_isolation_forest(self, train_features, test_features, test_labels):
        print("Running Isolation Forest...")
        clf = IsolationForest(random_state=42, contamination=0.05)
        clf.fit(train_features)
        
        # decision_function: average anomaly score of X of the base classifiers.
        # The anomaly score of an input sample is computed as the mean anomaly score of the trees in the forest.
        # The measure of normality of an observation given a tree is the depth of the leaf containing this observation.
        # Lower depth = more anomalous.
        # Scikit-learn implementation: higher = normal, lower = abnormal.
        # So we take -score.
        scores = -clf.decision_function(test_features)
        
        self._evaluate("IsolationForest", scores, test_labels)
        
    def run_knn(self, train_features, test_features, test_labels, k=5):
        print(f"Running k-NN (k={k})...")
        nbrs = NearestNeighbors(n_neighbors=k, algorithm='ball_tree').fit(train_features)
        
        # distances to k neighbors
        distances, _ = nbrs.kneighbors(test_features)
        
        # Anomaly score = mean distance to k neighbors
        scores = distances.mean(axis=1)
        
        self._evaluate(f"k-NN (k={k})", scores, test_labels)

    def _evaluate(self, name, scores, labels):
        roc_auc = roc_auc_score(labels, scores)
        precision, recall, _ = precision_recall_curve(labels, scores)
        pr_auc = auc(recall, precision)
        
        # F1 at best threshold (or just 95th percentile)
        # Let's pick threshold maximizing F1
        best_f1 = 0
        thresholds = np.percentile(scores, np.linspace(0, 100, 100))
        for th in thresholds:
            pred = (scores > th).astype(int)
            f1 = f1_score(labels, pred)
            if f1 > best_f1:
                best_f1 = f1
                
        print(f"[{name}] ROC AUC: {roc_auc:.4f}, PR AUC: {pr_auc:.4f}, Best F1: {best_f1:.4f}")
        
        # Save results
        with open(os.path.join(self.output_dir, 'baselines', 'results.csv'), 'a') as f:
            if os.stat(os.path.join(self.output_dir, 'baselines', 'results.csv')).st_size == 0:
                f.write("Method,ROC_AUC,PR_AUC,F1\n")
            f.write(f"{name},{roc_auc:.4f},{pr_auc:.4f},{best_f1:.4f}\n")
