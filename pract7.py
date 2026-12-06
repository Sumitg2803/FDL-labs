import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as T
import matplotlib.pyplot as plt

# 1. Dataset Setup
transform = T.ToTensor()

train_ds = torchvision.datasets.MNIST(
    './data', train=True, download=True, transform=transform
)

loader = torch.utils.data.DataLoader(
    train_ds, batch_size=128, shuffle=True
)

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# 2. Undercomplete Autoencoder Architecture
# (784 -> 32 -> 2 -> 32 -> 784)
class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 32),
            nn.ReLU(),
            nn.Linear(32, 2) # Bottleneck layer (2D latent space)
        )

        self.decoder = nn.Sequential(
            nn.Linear(2, 32),
            nn.ReLU(),
            nn.Linear(32, 28 * 28),
            nn.Sigmoid()
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), z

# 3. Training Loop
model = Autoencoder().to(device)

opt = optim.Adam(model.parameters(), lr=0.003)
criterion = nn.MSELoss()

for epoch in range(10):
    model.train()

    for imgs, _ in loader:
        imgs = imgs.to(device)
        flat_imgs = imgs.view(imgs.size(0), -1)

        opt.zero_grad()

        recon, _ = model(imgs)
        loss = criterion(recon, flat_imgs)

        loss.backward()
        opt.step()

# 4. Latent Space Visualization
model.eval()

latents, targets = [], []

with torch.no_grad():
    for imgs, labels in loader:
        _, z = model(imgs.to(device))

        latents.append(z.cpu())
        targets.append(labels)

latents = torch.cat(latents).numpy()
targets = torch.cat(targets).numpy()

plt.figure(figsize=(8, 6))

scatter = plt.scatter(
    latents[:, 0],
    latents[:, 1],
    c=targets,
    cmap='tab10',
    alpha=0.6,
    s=2
)

plt.colorbar(scatter, ticks=range(10), label='Digit Class')
plt.title('MNIST 2D Latent Space Representation')
plt.xlabel('Latent Dim 1')
plt.ylabel('Latent Dim 2')
plt.grid(True)
plt.show()
