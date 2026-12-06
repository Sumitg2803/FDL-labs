import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

# Dataset Setup
text = (
    "deep learning with recurrent neural networks and "
    "long short term memory networks "
) * 10

chars = sorted(list(set(text)))
c2i = {c: i for i, c in enumerate(chars)}
i2c = {i: c for i, c in enumerate(chars)}

vocab_sz, seq_len = len(chars), 25

X = torch.tensor([
    [c2i[c] for c in text[i:i+seq_len]]
    for i in range(len(text)-seq_len)
])

Y = torch.tensor([
    [c2i[c] for c in text[i+1:i+seq_len+1]]
    for i in range(len(text)-seq_len)
])

dev = 'cuda' if torch.cuda.is_available() else 'cpu'

# Flexible Character Language Model Architecture
class CharLM(nn.Module):
    def __init__(self, cell='rnn', dim=64):
        super().__init__()
        self.emb = nn.Embedding(vocab_sz, 32)

        self.rnn = (
            nn.RNN(32, dim, batch_first=True)
            if cell == 'rnn'
            else nn.LSTM(32, dim, batch_first=True)
        )

        self.fc = nn.Linear(dim, vocab_sz)

    def forward(self, x):
        out, _ = self.rnn(self.emb(x))
        return self.fc(out)

# Training & Inference
def train(model, epochs=150):
    opt = optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()
    losses = []

    for _ in range(epochs):
        model.train()
        x, y = X.to(dev), Y.to(dev)

        opt.zero_grad()
        loss = loss_fn(model(x).transpose(1, 2), y)
        loss.backward()
        opt.step()

        losses.append(loss.item())

    return losses

def generate(model, seed="deep ", n=50):
    model.eval()

    inp = torch.tensor([
        [c2i[c] for c in seed]
    ]).to(dev)

    res = seed

    with torch.no_grad():
        for _ in range(n):
            nxt = model(inp)[:, -1, :].argmax(-1).item()
            res += i2c[nxt]

            inp = torch.cat([
                inp[:, 1:],
                torch.tensor([[nxt]]).to(dev)
            ], dim=1)

    return res

# Run & Visualize
rnn = CharLM('rnn').to(dev)
lstm = CharLM('lstm').to(dev)

l_rnn = train(rnn)
l_lstm = train(lstm)

print(f"RNN Output: {generate(rnn)}")
print(f"LSTM Output: {generate(lstm)}")

plt.figure(figsize=(7, 3.5))

plt.plot(l_rnn, label='Vanilla RNN')
plt.plot(l_lstm, label='LSTM')

plt.title('RNN vs LSTM Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.show()
