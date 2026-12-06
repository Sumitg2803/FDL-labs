import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as T
import matplotlib.pyplot as plt

# 1. Dataset Setup
transform = T.Compose([
    T.ToTensor(),
    T.Normalize((0.5,), (0.5,))
])

tr_ds = torchvision.datasets.CIFAR10(
    './data', train=True, download=True, transform=transform
)

te_ds = torchvision.datasets.CIFAR10(
    './data', train=False, download=True, transform=transform
)

tr_ld = torch.utils.data.DataLoader(
    tr_ds, batch_size=64, shuffle=True
)

te_ld = torch.utils.data.DataLoader(
    te_ds, batch_size=64, shuffle=False
)

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# 2. Configurable CNN Module
class CNN(nn.Module):
    def __init__(self, bn=False, do=False):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32) if bn else nn.Identity(),
            nn.ReLU(),

            nn.MaxPool2d(2, 2),
            nn.Flatten(),

            nn.Linear(32 * 16 * 16, 128),
            nn.BatchNorm1d(128) if bn else nn.Identity(),
            nn.ReLU(),

            nn.Dropout(0.5) if do else nn.Identity(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.net(x)

# 3. Train & Evaluate Function
def train_eval(model, epochs=5):
    opt = optim.Adam(model.parameters(), lr=0.001)
    crit = nn.CrossEntropyLoss()

    losses, accs = [], []

    for _ in range(epochs):
        model.train()
        l_sum = 0.0

        for x, y in tr_ld:
            x, y = x.to(device), y.to(device)

            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()

            l_sum += loss.item()

        losses.append(l_sum / len(tr_ld))

        model.eval()
        corr = 0

        with torch.no_grad():
            for x, y in te_ld:
                x, y = x.to(device), y.to(device)
                corr += (
                    model(x).argmax(1) == y
                ).sum().item()

        accs.append((corr / len(te_ds)) * 100)

    return losses, accs

# 4. Run Experiments & Plot Side-by-Side
models = {
    'Base': CNN(),
    'BN': CNN(bn=True),
    'Dropout': CNN(do=True),
    'BN+Dropout': CNN(bn=True, do=True)
}

res = {
    name: train_eval(m.to(device))
    for name, m in models.items()
}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

for k, (l, a) in res.items():
    ax1.plot(l, label=k)
    ax2.plot(a, label=k)

ax1.set_title("Training Loss")
ax1.legend()

ax2.set_title("Validation Accuracy (%)")
ax2.legend()

plt.show()
