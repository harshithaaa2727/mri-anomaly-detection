from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from io import BytesIO
from PIL import Image
import numpy as np
import torch
from torchvision import transforms
from models.transformer_autoencoder import TransformerAutoencoder
import base64
import matplotlib.pyplot as plt

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = TransformerAutoencoder()
model.load_state_dict(torch.load('results/checkpoints/model_epoch_20.pth', map_location='cpu'))
model.eval()

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.Grayscale(),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

def tensor_to_base64(tensor_img):
    np_img = tensor_img.squeeze().numpy()
    np_img = (np_img - np_img.min()) / (np_img.max() - np_img.min()) * 255
    img = Image.fromarray(np_img.astype(np.uint8))
    buffered = BytesIO()
    img.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode()

def tensor_to_base64_heatmap(tensor_img):
    np_img = tensor_img.squeeze().numpy()
    # Normalize 0-1 to create heatmap
    np_img = (np_img - np_img.min()) / (np_img.max() - np_img.min() + 1e-8)
    
    plt.figure(figsize=(2.5,2.5), dpi=100)
    plt.axis('off')
    plt.imshow(np_img, cmap='Reds')
    
    buf = BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
    plt.close()
    buf.seek(0)
    return base64.b64encode(buf.read()).decode()

@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    contents = await file.read()
    img = Image.open(BytesIO(contents)).convert('L')
    input_tensor = transform(img).unsqueeze(0)

    with torch.no_grad():
        output, _ = model(input_tensor)
    output = output.squeeze(0)

    anomaly_map = torch.abs(input_tensor.squeeze(0) - output)

    anomaly_score = torch.mean((input_tensor.squeeze(0) - output) ** 2).item()

    input_img_encoded = tensor_to_base64(input_tensor)
    recon_img_encoded = tensor_to_base64(output)
    anomaly_map_encoded = tensor_to_base64_heatmap(anomaly_map)

    return JSONResponse({
        "input_img": input_img_encoded,
        "reconstruction": recon_img_encoded,
        "anomaly_map": anomaly_map_encoded,
        "anomaly_score": anomaly_score
    })

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
