import torch
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
from datasets.dataset_loader import get_loader
from models.transformer_autoencoder import TransformerAutoencoder
from models.cnn_autoencoder import CNNAutoencoder
import numpy as np

def get_scores_and_labels(model, loader, device):
    scores = []
    model.eval()
    with torch.no_grad():
        for imgs in loader:
            imgs = imgs.to(device)
            out = model(imgs)
            # Handle both tuple output and single tensor output
            if isinstance(out, tuple):
                outputs = out[0]
            else:
                outputs = out
            loss = torch.mean((outputs - imgs) ** 2, dim=[1,2,3])  # per-image MSE
            scores.extend(loss.cpu().numpy())
    return scores

if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Choose which model to evaluate here:
    model_type = 'transformer'  # or 'cnn'

    if model_type == 'transformer':
        model = TransformerAutoencoder().to(device)
        model.load_state_dict(torch.load('results/checkpoints/model_epoch_20.pth'))
    elif model_type == 'cnn':
        model = CNNAutoencoder().to(device)
        model.load_state_dict(torch.load('results/checkpoints/cnn_model_epoch_20.pth'))
    else:
        raise ValueError("Unsupported model_type. Choose 'transformer' or 'cnn'.")

    # Load normal and anomaly test data
    normal_loader = get_loader('data/test_normal', batch_size=1, shuffle=False)
    anomaly_loader = get_loader('data/test_anomaly', batch_size=1, shuffle=False)

    scores_normal = get_scores_and_labels(model, normal_loader, device)
    scores_anomaly = get_scores_and_labels(model, anomaly_loader, device)

    scores = np.array(scores_normal + scores_anomaly)
    labels = np.array([0]*len(scores_normal) + [1]*len(scores_anomaly))  # 0=normal, 1=anomaly

    roc_auc = roc_auc_score(labels, scores)
    print(f"ROC-AUC Score: {roc_auc:.4f}")

    # Threshold: mean + 2*std of normal scores
    threshold = np.mean(scores_normal) + 2*np.std(scores_normal)
    preds = (scores > threshold).astype(int)

    precision = precision_score(labels, preds)
    recall = recall_score(labels, preds)
    f1 = f1_score(labels, preds)
    print(f"Threshold: {threshold:.4f}")
    print(f"Precision: {precision:.4f}, Recall: {recall:.4f}, F1-score: {f1:.4f}")
