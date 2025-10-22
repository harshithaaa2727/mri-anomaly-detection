import torch
from datasets.dataset_loader import get_loader
from models.transformer_autoencoder import TransformerAutoencoder
import matplotlib.pyplot as plt
import numpy as np

def anomaly_scores(model, data_loader, device):
    model.eval()
    scores = []
    originals = []
    reconstructions = []

    with torch.no_grad():
        for imgs in data_loader:
            imgs = imgs.to(device)
            outputs, _ = model(imgs)
            loss = torch.mean((outputs - imgs) ** 2, dim=[1,2,3])  # per-image MSE
            scores.extend(loss.cpu().numpy())
            originals.extend(imgs.cpu().numpy())
            reconstructions.extend(outputs.cpu().numpy())
    return scores, originals, reconstructions

def plot_anomaly(original, reconstruction, score):
    diff = np.abs(original - reconstruction).squeeze()
    plt.figure(figsize=(12,4))
    plt.subplot(1,3,1)
    plt.title("Input Image")
    plt.imshow(original.squeeze(), cmap='gray')
    plt.subplot(1,3,2)
    plt.title("Reconstruction")
    plt.imshow(reconstruction.squeeze(), cmap='gray')
    plt.subplot(1,3,3)
    plt.title(f"Anomaly Map\nScore: {score:.4f}")
    plt.imshow(diff, cmap='hot')
    plt.show()

if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = TransformerAutoencoder().to(device)
    model.load_state_dict(torch.load('results/checkpoints/model_epoch_20.pth'))
    
    # Load test data (anomalous or normal)
    test_loader = get_loader('data/test_anomaly', batch_size=1, shuffle=False)
    
    scores, originals, reconstructions = anomaly_scores(model, test_loader, device)

    # Visualize a few examples with high reconstruction error (likely anomalies)
    for i in range(min(5, len(scores))):
        plot_anomaly(originals[i], reconstructions[i], scores[i])
