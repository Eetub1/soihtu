import numpy as np
from sklearn.datasets import make_moons
from soihtu import nn
from soihtu import optim


def train():
    epochs = 200
    lr = 1

    criterion = nn.BCELoss()
    optimizer = optim.SGD(model.parameters(), lr=lr)

    for i in range(epochs):
        y_prob = model.forward(x)
        loss = criterion(y_prob, y)
        model.backward(criterion.backward())
        optimizer.step()
        print(f"Iteration {i}, loss: {loss:.5f}, accuracy: {np.mean((y_prob > 0.5) == y) * 100:.2f}%")

np.random.seed(42)
model = nn.Sequential(
    nn.Linear(2, 50, init="kaiming"),
    nn.ReLU(),
    nn.Linear(50, 1, init="xavier"),
    nn.Sigmoid(),
)

x, y = make_moons(n_samples=513, noise=0.1, random_state=42)
y = y.reshape(-1, 1)

train() # accuracy with automatic backprop: 99.61%