import torch
import torch.nn as nn
import torchvision as tv
import torchvision.transforms as T
import matplotlib.pyplot as plt

# 1. Setup Data & Device
ld = torch.utils.data.DataLoader(
    tv.datasets.MNIST(
        './data',
        download=True,
        transform=T.Compose([
            T.ToTensor(),
            T.Normalize((0.5,), (0.5,))
        ])
    ),
    128,
    True
)

dev = 'cuda' if torch.cuda.is_available() else 'cpu'

# 2. Generator & Discriminator
class Gen(nn.Module):
    def __init__(self):
        super().__init__()

        self.m = nn.Sequential(
            nn.ConvTranspose2d(100, 128, 7),
            nn.BatchNorm2d(128),
            nn.ReLU(),

            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.ConvTranspose2d(64, 1, 4, 2, 1),
            nn.Tanh()
        )

    def forward(self, z):
        return self.m(z.view(-1, 100, 1, 1))

class Disc(nn.Module):
    def __init__(self):
        super().__init__()

        self.m = nn.Sequential(
            nn.Conv2d(1, 64, 4, 2, 1),
            nn.LeakyReLU(0.2),

            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),

            nn.Conv2d(128, 1, 7),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.m(x).view(-1)

# 3. Training Loop
G, D = Gen().to(dev), Disc().to(dev)

oG = torch.optim.Adam(
    G.parameters(), 2e-4, (0.5, 0.999)
)

oD = torch.optim.Adam(
    D.parameters(), 2e-4, (0.5, 0.999)
)

crit = nn.BCELoss()
fixed_z = torch.randn(16, 100, device=dev)

g_l, d_l = [], []

for _ in range(10):
    for x, _ in ld:
        b = x.size(0)

        x = x.to(dev)
        r_l = torch.ones(b, device=dev)
        f_l = torch.zeros(b, device=dev)

        # Train Discriminator & Generator
        fake = G(torch.randn(b, 100, device=dev))

        lD = crit(D(x), r_l) + crit(D(fake.detach()), f_l)

        oD.zero_grad()
        lD.backward()
        oD.step()

        lG = crit(D(fake), r_l)

        oG.zero_grad()
        lG.backward()
        oG.step()

        g_l.append(lG.item())
        d_l.append(lD.item())

# 4. Plots
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4))

ax1.plot(g_l, label='G')
ax1.plot(d_l, label='D')
ax1.legend()
ax1.set_title('DCGAN Loss')

G.eval()

with torch.no_grad():
    samples = G(fixed_z).cpu()

grid = tv.utils.make_grid(
    samples,
    nrow=4,
    normalize=True
).permute(1, 2, 0)

ax2.imshow(grid)
ax2.axis('off')
ax2.set_title('Generated Digits')

plt.show()
