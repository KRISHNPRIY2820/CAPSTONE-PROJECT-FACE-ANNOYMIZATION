# =========================================
# Face Anonymization -
# =========================================

import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Transform
transform = transforms.Compose([
    transforms.Resize((64,64)),
    transforms.ToTensor()
])

# Dataset
dataset = datasets.ImageFolder("path_to_dataset", transform=transform)
loader = DataLoader(dataset, batch_size=8, shuffle=True)

# ======================
# SIMPLE MODEL
# ======================

class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64*64*3, 128),
            nn.ReLU()
        )
        self.generator = nn.Sequential(
            nn.Linear(128, 64*64*3),
            nn.Tanh()
        )

    def forward(self, x):
        feat = self.encoder(x)

        # add random noise (anonymization idea)
        noise = torch.randn_like(feat)
        feat = feat + noise

        out = self.generator(feat)
        return out.view(-1, 3, 64, 64)


model = SimpleModel().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.L1Loss()

# ======================
# TRAIN LOOP
# ======================

for epoch in range(2):

    for imgs, _ in loader:

        imgs = imgs.to(device)

        output = model(imgs)

        loss = loss_fn(output, imgs)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

print("Done")
