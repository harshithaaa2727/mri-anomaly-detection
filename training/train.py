import torch
import torch.nn as nn
import torch.optim as optim
from datasets.dataset_loader import get_loader
from models.transformer_autoencoder import TransformerAutoencoder
import os

def train_model(data_dir, save_dir, epochs=20, batch_size=16, lr=0.0001, device='cuda' if torch.cuda.is_available() else 'cpu'):
    train_loader = get_loader(data_dir, batch_size=batch_size)
    model = TransformerAutoencoder().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for images in train_loader:
            images = images.to(device)
            optimizer.zero_grad()
            outputs, _ = model(images)
            loss = criterion(outputs, images)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)

        epoch_loss = running_loss / len(train_loader.dataset)
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {epoch_loss:.6f}")

        # Save checkpoint every 5 epochs
        if (epoch + 1) % 5 == 0:
            checkpoint_path = os.path.join(save_dir, f'model_epoch_{epoch+1}.pth')
            torch.save(model.state_dict(), checkpoint_path)
            print(f"Model checkpoint saved at {checkpoint_path}")

if __name__ == "__main__":
    data_folder = 'data/train_normal'
    checkpoint_folder = 'results/checkpoints'
    train_model(data_folder, checkpoint_folder)
