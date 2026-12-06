import io
import torch
import torch.nn as nn
import torchvision as tv
import torchvision.transforms as T

from flask import Flask, request, jsonify
from PIL import Image


# 1. Fine-Tune Pretrained ResNet18
device = 'cuda' if torch.cuda.is_available() else 'cpu'

model = tv.models.resnet18(
    weights=tv.models.ResNet18_Weights.DEFAULT
)

for p in model.parameters():
    p.requires_grad = False

model.fc = nn.Linear(model.fc.in_features, 2)
model = model.to(device)


# Synthetic Data (Replace X, y with a real dataset if needed)
X = torch.randn(100, 3, 224, 224)
y = torch.randint(0, 2, (100,))

ld = torch.utils.data.DataLoader(
    torch.utils.data.TensorDataset(X, y),
    batch_size=16
)

opt = torch.optim.Adam(model.fc.parameters(), lr=1e-3)
crit = nn.CrossEntropyLoss()

model.train()

for _ in range(2):
    for x_b, y_b in ld:
        x_b = x_b.to(device)
        y_b = y_b.to(device)

        opt.zero_grad()
        loss = crit(model(x_b), y_b)
        loss.backward()
        opt.step()


# 2. Export to TorchScript
model.eval()

traced_model = torch.jit.trace(
    model,
    torch.randn(1, 3, 224, 224).to(device)
)

traced_model.save("model.pt")


# 3. Flask Server Setup
app = Flask(__name__)

CLASSES = ['cat', 'dog']

transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file'}), 400

    img = Image.open(
        io.BytesIO(request.files['file'].read())
    ).convert('RGB')

    tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        out = traced_model(tensor)
        idx = torch.argmax(out, dim=1).item()

    return jsonify({
        'class_id': idx,
        'label': CLASSES[idx]
    })


if __name__ == '__main__':
    print("Serving model on http://127.0.0.1:5000/predict...")
    app.run(host='0.0.0.0', port=5000)
