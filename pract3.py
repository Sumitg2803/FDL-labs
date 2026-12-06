import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons

# 1. Dataset & Activation Functions Setup
X, y = make_moons(n_samples=400, noise=0.2, random_state=42)
y = y.reshape(-1, 1)

acts = {
    'Sigmoid': (
        lambda z: 1 / (1 + np.exp(-np.clip(z, -500, 500))),
        lambda a: a * (1 - a)
    ),
    'Tanh': (
        lambda z: np.tanh(z),
        lambda a: 1 - a**2
    ),
    'ReLU': (
        lambda z: np.maximum(0, z),
        lambda a: (a > 0).astype(float)
    ),
    'Leaky ReLU': (
        lambda z: np.where(z > 0, z, 0.01 * z),
        lambda a: np.where(a > 0, 1.0, 0.01)
    )
}

# 2. Compact MLP for Convergence Comparison
class MLP:
    def __init__(self, act_name):
        np.random.seed(42)
        self.act, self.d_act = acts[act_name]

        self.W1 = np.random.randn(2, 16) * np.sqrt(2 / 2)
        self.b1 = np.zeros((1, 16))

        self.W2 = np.random.randn(16, 1) * np.sqrt(2 / 16)
        self.b2 = np.zeros((1, 1))

    def train(self, lr=0.05, epochs=300):
        losses = []

        for _ in range(epochs):
            a1 = self.act(X @ self.W1 + self.b1)

            a2 = 1 / (
                1 + np.exp(
                    -np.clip(a1 @ self.W2 + self.b2, -500, 500)
                )
            )

            losses.append(
                -np.mean(
                    y * np.log(a2 + 1e-8)
                    + (1 - y) * np.log(1 - a2 + 1e-8)
                )
            )

            dz2 = a2 - y
            dz1 = (dz2 @ self.W2.T) * self.d_act(a1)

            self.W2 -= lr * (a1.T @ dz2) / len(X)
            self.b2 -= lr * np.sum(
                dz2, axis=0, keepdims=True
            ) / len(X)

            self.W1 -= lr * (X.T @ dz1) / len(X)
            self.b1 -= lr * np.sum(
                dz1, axis=0, keepdims=True
            ) / len(X)

        return losses

# Plot Convergence
for name in acts:
    plt.plot(MLP(name).train(), label=name)

plt.title("Convergence Speed")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.show()

# 3. 3D Loss Landscape Visualizer
def plot_surface(act_name):
    m = MLP(act_name)

    v1 = np.random.randn(*m.W1.shape)
    v2 = np.random.randn(*m.W1.shape)

    grid = np.linspace(-3, 3, 30)
    a, b = np.meshgrid(grid, grid)
    Z = np.zeros_like(a)

    for i in range(30):
        for j in range(30):
            a1 = m.act(
                X @ (m.W1 + a[i, j] * v1 + b[i, j] * v2)
                + m.b1
            )

            a2 = 1 / (
                1 + np.exp(
                    -np.clip(a1 @ m.W2 + m.b2, -500, 500)
                )
            )

            Z[i, j] = -np.mean(
                y * np.log(a2 + 1e-8)
                + (1 - y) * np.log(1 - a2 + 1e-8)
            )

    fig = plt.figure(figsize=(5, 4))
    ax = fig.add_subplot(111, projection='3d')

    ax.plot_surface(a, b, Z, cmap='viridis')
    plt.title(f"Loss Surface: {act_name}")
    plt.show()

# Plot Loss Surfaces
plot_surface('Sigmoid')
plot_surface('ReLU')
