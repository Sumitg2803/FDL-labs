import numpy as np, matplotlib.pyplot as plt
from sklearn.datasets import make_moons

# Data setup
X, y = make_moons(n_samples=300, noise=0.2, random_state=42)
y = y.reshape(-1, 1)

def plot(pred_fn, title):
    xx, yy = np.meshgrid(
        np.linspace(X[:,0].min()-0.5, X[:,0].max()+0.5, 200),
        np.linspace(X[:,1].min()-0.5, X[:,1].max()+0.5, 200)
    )
    Z = pred_fn(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    plt.contourf(xx, yy, Z, alpha=0.3, cmap='Spectral')
    plt.scatter(X[:,0], X[:,1], c=y.ravel(), cmap='Spectral', edgecolors='k')
    plt.title(title)
    plt.show()

# 1. Single Perceptron
class Perceptron:
    def fit(self, X, y, lr=0.1, epochs=1000):
        self.w, self.b = np.zeros((X.shape[1], 1)), 0.0
        for _ in range(epochs):
            e = (1 / (1 + np.exp(-(X @ self.w + self.b)))) - y
            self.w -= lr * (X.T @ e) / len(X)
            self.b -= lr * np.sum(e) / len(X)

    def predict(self, X):
        return ((1 / (1 + np.exp(-(X @ self.w + self.b)))) >= 0.5).astype(int)

p = Perceptron()
p.fit(X, y)
plot(p.predict, "Perceptron (Linear)")

# 2. 2-Layer MLP
class MLP:
    def fit(self, X, y, hidden=8, lr=0.1, epochs=3000):
        np.random.seed(42)
        self.W1, self.b1 = np.random.randn(X.shape[1], hidden)*0.1, np.zeros((1, hidden))
        self.W2, self.b2 = np.random.randn(hidden, 1)*0.1, np.zeros((1, 1))

        for _ in range(epochs):
            a1 = np.tanh(X @ self.W1 + self.b1)
            a2 = 1 / (1 + np.exp(-(a1 @ self.W2 + self.b2)))
            dz2 = a2 - y
            dz1 = (dz2 @ self.W2.T) * (1 - a1**2)

            self.W2 -= lr * (a1.T @ dz2) / len(X)
            self.b2 -= lr * np.sum(dz2, axis=0, keepdims=True) / len(X)
            self.W1 -= lr * (X.T @ dz1) / len(X)
            self.b1 -= lr * np.sum(dz1, axis=0, keepdims=True) / len(X)

    def predict(self, X):
        a1 = np.tanh(X @ self.W1 + self.b1)
        return ((1 / (1 + np.exp(-(a1 @ self.W2 + self.b2)))) >= 0.5).astype(int)

mlp = MLP()
mlp.fit(X, y)
plot(mlp.predict, "2-Layer MLP (Non-Linear)")
