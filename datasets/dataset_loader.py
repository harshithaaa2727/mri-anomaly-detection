import os
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

class MedicalDataset(Dataset):
    def __init__(self, image_dir, transform=None):
        self.image_dir = image_dir
        self.images = os.listdir(image_dir)
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = os.path.join(self.image_dir, self.images[idx])
        image = Image.open(img_path).convert('L')  # convert to grayscale
        if self.transform:
            image = self.transform(image)
        return image

def get_loader(image_dir, batch_size=8, shuffle=True):
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    dataset = MedicalDataset(image_dir, transform=transform)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
