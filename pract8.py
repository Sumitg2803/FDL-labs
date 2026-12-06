import torch
import torch.nn as nn
import torchvision as tv
import torchvision.transforms as T
import matplotlib.pyplot as plt
import numpy as np

# 1. Data & Setup
ld = torch.utils.data.DataLoader(
    tv.datasets.MNIST(
        './data',
        download=True,
        transform=T.ToTensor()
    ),
    128,
    True
)

dev = 'cuda' if torch.cuda.is_available() else 'cpu'

# 2. Ultra-Compact VAE Model
class VAE(nn.Module):
    def __init__(self):
        super().__init__()

        self.e = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 256),
            nn.ReLU()
        )

        self.mu = nn.Linear(256, 2)
        self.lv = nn.Linear(256, 2)

        self.d = nn.Sequential(
            nn.Linear(2, 256),
            nn.ReLU(),
            nn.Linear(256, 784),
            nn.Sigmoid()
        )

    def forward(self, x):
        h = self.e(x)

        m, v = self.mu(h), self.lv(h)

        # Reparameterization Trick
        z = m + torch.randn_like(m) * torch.exp(0.5 * v)

        return self.d(z), m, v

# 3. Training
m = VAE().to(dev)
opt = torch.optim.Adam(m.parameters(), lr=1e-3)

for _ in range(10):
    for x, _ in ld:
        x = x.to(dev)

        r, mu, lv = m(x)

        loss = (
            nn.functional.binary_cross_entropy(
                r, x.view(-1, 784), reduction='sum'
            )
            - 0.5 * torch.sum(
                1 + lv - mu.pow(2) - lv.exp()
            )
        )

        opt.zero_grad()
        loss.backward()
        opt.step()

# 4. Plot 15x15 Latent Grid
m.eval()

grid = np.linspace(-3, 3, 15)
canvas = np.empty((28 * 15, 28 * 15))

with torch.no_grad():
    for i, y in enumerate(grid):
        for j, x in enumerate(grid):
            z = torch.tensor(
                [[x, y]], dtype=torch.float32
            ).to(dev)

            canvas[
                (14 - i) * 28:(15 - i) * 28,
                j * 28:(j + 1) * 28
            ] = m.d(z).cpu().reshape(28, 28)

plt.figure(figsize=(7, 7))
plt.imshow(canvas, cmap='gray')
plt.axis('off')
plt.show()
