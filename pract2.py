import numpy as np
import matplotlib.pyplot as plt
from torchvision.datasets import MNIST

# 1. Load & flatten MNIST data
tr = MNIST('./data', train=True, download=True)
te = MNIST('./data', train=False, download=True)

X_tr = tr.data.numpy().reshape(-1, 784) / 255.0
y_tr = np.eye(10)[tr.targets.numpy()]

X_te = te.data.numpy().reshape(-1, 784) / 255.0
y_te = te.targets.numpy()

# 2. MLP with forward/backward passes
class MLP:
    def __init__(self, in_d=784, h_d=128, out_d=10):
        # Weight initialization
        self.P = {
            'W1': np.random.randn(in_d, h_d) * np.sqrt(2/in_d),
            'b1': np.zeros((1, h_d)),
            'W2': np.random.randn(h_d, out_d) * np.sqrt(2/h_d),
            'b2': np.zeros((1, out_d))
        }

    def forward(self, X):
        self.z1 = X @ self.P['W1'] + self.P['b1']
        self.a1 = np.maximum(0, self.z1) # ReLU activation

        z2 = self.a1 @ self.P['W2'] + self.P['b2']
        ex = np.exp(z2 - np.max(z2, axis=1, keepdims=True))

        self.a2 = ex / np.sum(ex, axis=1, keepdims=True) # Softmax
        return self.a2

    def backward(self, X, Y):
        m = len(X)

        dz2 = self.a2 - Y # Softmax error
        dW2 = (self.a1.T @ dz2) / m
        db2 = np.sum(dz2, axis=0, keepdims=True) / m

        dz1 = (dz2 @ self.P['W2'].T) * (self.z1 > 0) # ReLU derivative
        dW1 = (X.T @ dz1) / m
        db1 = np.sum(dz1, axis=0, keepdims=True) / m

        return {
            'W1': dW1,
            'b1': db1,
            'W2': dW2,
            'b2': db2
        }

# 3. Custom Optimizers (SGD, Momentum, Adam)
class SGD:
    def __init__(self, lr=0.1):
        self.lr = lr

    def update(self, P, G):
        for k in P:
            P[k] -= self.lr * G[k]

class Momentum:
    def __init__(self, lr=0.01, b=0.9):
        self.lr, self.b, self.v = lr, b, {}

    def update(self, P, G):
        if not self.v:
            self.v = {k: np.zeros_like(p) for k, p in P.items()}

        for k in P:
            self.v[k] = self.b * self.v[k] + self.lr * G[k]
            P[k] -= self.v[k]

class Adam:
    def __init__(self, lr=0.001, b1=0.9, b2=0.999):
        self.lr, self.b1, self.b2, self.m, self.v, self.t = (
            lr, b1, b2, {}, {}, 0
        )

    def update(self, P, G):
        if not self.m:
            self.m = {k: np.zeros_like(p) for k, p in P.items()}
            self.v = {k: np.zeros_like(p) for k, p in P.items()}

        self.t += 1

        for k in P:
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * G[k]
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * (G[k]**2)

            m_hat = self.m[k] / (1 - self.b1**self.t)
            v_hat = self.v[k] / (1 - self.b2**self.t)

            P[k] -= self.lr * m_hat / (np.sqrt(v_hat) + 1e-8)

# 4. Train models & plot results
opts = {
    'SGD': SGD(),
    'Momentum': Momentum(),
    'Adam': Adam()
}

for name, opt in opts.items():
    model = MLP()
    losses = []

    for epoch in range(5): # Short 5-epoch training loop
        idx = np.random.permutation(len(X_tr))
        X_s, Y_s = X_tr[idx], y_tr[idx]
        epoch_loss = 0

        for i in range(0, len(X_tr), 128):
            xb = X_s[i:i+128]
            yb = Y_s[i:i+128]

            preds = model.forward(xb)

            epoch_loss += -np.mean(
                np.sum(yb * np.log(preds + 1e-8), axis=1)
            )

            grads = model.backward(xb, yb)
            opt.update(model.P, grads)

        losses.append(epoch_loss / (len(X_tr) // 128))

    acc = np.mean(
        np.argmax(model.forward(X_te), axis=1) == y_te
    ) * 100

    print(f"{name} Acc: {acc:.2f}%")

    plt.plot(range(1, 6), losses, label=name)

plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.show()
