import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as T
import matplotlib.pyplot as plt

# 1. Dataset & Loaders
transform = T.Compose([
    T.ToTensor(),
    T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

train_ds = torchvision.datasets.CIFAR10(
    './data', train=True, download=True, transform=transform
)

val_ds = torchvision.datasets.CIFAR10(
    './data', train=False, download=True, transform=transform
)

train_loader = torch.utils.data.DataLoader(
    train_ds, batch_size=64, shuffle=True
)

val_loader = torch.utils.data.DataLoader(
    val_ds, batch_size=64, shuffle=False
)

# 2. CNN Architecture (Conv -> Pool -> FC)
class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            # Output: 16 x 32 x 32

            nn.ReLU(),

            nn.MaxPool2d(2, 2),
            # Output: 16 x 16 x 16

            nn.Flatten(),

            nn.Linear(16 * 16 * 16, 128),
            # FC Layer 1

            nn.ReLU(),

            nn.Linear(128, 10)
            # Output Layer (10 classes)
        )

    def forward(self, x):
        return self.net(x)

# 3. Training & Evaluation Setup
device = 'cuda' if torch.cuda.is_available() else 'cpu'

model = SmallCNN().to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

train_losses, val_accs = [], []

# 4. Training Loop (5 Epochs)
for epoch in range(5):
    model.train()
    running_loss = 0.0

    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device)

        optimizer.zero_grad()

        loss = criterion(model(imgs), labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    train_losses.append(running_loss / len(train_loader))

    # Validation
    model.eval()
    correct, total = 0, 0

    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(device), labels.to(device)

            preds = model(imgs).argmax(dim=1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)

    val_acc = (correct / total) * 100
    val_accs.append(val_acc)

    print(
        f"Epoch {epoch+1}/5 - "
        f"Train Loss: {train_losses[-1]:.4f} | "
        f"Val Acc: {val_acc:.2f}%"
    )

# 5. Plot Training Loss and Validation Accuracy Curves
fig, ax1 = plt.subplots(figsize=(7, 4))

ax1.plot(
    range(1, 6), train_losses, 'g-', label='Train Loss'
)
ax1.set_xlabel('Epochs')
ax1.set_ylabel('Loss', color='g')

ax2 = ax1.twinx()

ax2.plot(
    range(1, 6), val_accs, 'b-', label='Val Accuracy'
)
ax2.set_ylabel('Accuracy (%)', color='b')

plt.title('CIFAR-10 Training & Validation Performance')
plt.show()
