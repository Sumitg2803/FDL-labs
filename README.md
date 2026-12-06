# FDL Practicals (1 to 10)

This workspace contains the 10 practical implementations extracted from `FDL exam code.pdf` as `pract1.py` through `pract10.py`.

## Install All Dependencies at Once

If you want to run all 10 practicals in a single Python environment:

```bash
pip install numpy matplotlib scikit-learn torch torchvision flask pillow
```

---

## Per-Practical Installation Requirements

All 10 practicals require third-party Python packages (none use only the Python standard library).

| Practical | Topic | Required Packages | Installation Command |
| :--- | :--- | :--- | :--- |
| `pract1.py` | Perceptron and MLP from Scratch | `numpy`, `matplotlib`, `scikit-learn` | `pip install numpy matplotlib scikit-learn` |
| `pract2.py` | Backpropagation and Optimization (MNIST) | `numpy`, `matplotlib`, `torch`, `torchvision` | `pip install numpy matplotlib torch torchvision` |
| `pract3.py` | Activation Functions and Loss Landscapes | `numpy`, `matplotlib`, `scikit-learn` | `pip install numpy matplotlib scikit-learn` |
| `pract4.py` | Convolutional Neural Networks (CIFAR-10) | `torch`, `torchvision`, `matplotlib` | `pip install torch torchvision matplotlib` |
| `pract5.py` | Regularization — Dropout and Batch Normalization | `torch`, `torchvision`, `matplotlib` | `pip install torch torchvision matplotlib` |
| `pract6.py` | Recurrent Neural Networks (RNNs) and LSTM | `torch`, `matplotlib` | `pip install torch matplotlib` |
| `pract7.py` | Autoencoders for Dimensionality Reduction | `torch`, `torchvision`, `matplotlib` | `pip install torch torchvision matplotlib` |
| `pract8.py` | Variational Autoencoders (VAE) | `torch`, `torchvision`, `matplotlib`, `numpy` | `pip install torch torchvision matplotlib numpy` |
| `pract9.py` | Generative Adversarial Networks (DCGAN) | `torch`, `torchvision`, `matplotlib` | `pip install torch torchvision matplotlib` |
| `pract10.py` | Transfer Learning and Flask Deployment | `torch`, `torchvision`, `flask`, `pillow` | `pip install torch torchvision flask pillow` |

> **Note:** `pract2.py`, `pract4.py`, `pract5.py`, `pract7.py`, `pract8.py`, and `pract9.py` automatically download MNIST or CIFAR-10 into `./data` on first run (requires internet access). `pract10.py` downloads pretrained ResNet18 weights on first run and starts a local Flask server on `http://127.0.0.1:5000/predict`.
