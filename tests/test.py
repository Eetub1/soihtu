import numpy as np
from sklearn.datasets import make_moons
from soihtu import nn


def train():
    epochs = 200
    lr = 1

    criterion = nn.BCELoss()

    for i in range(epochs):
        # forward pass
        y_prob = model.forward(x)

        # calculate loss
        loss = criterion(y_prob, y)
        accuracy = np.mean((y_prob > 0.5) == y)
        print(f"Iteration {i}, loss: {loss:.5f}, accuracy: {accuracy * 100:.2f}%")
        
        # calculate gradients
        model.backward(criterion.backward())

        # update weights
        model.update(lr)


np.random.seed(42)

model = nn.Sequential(
    nn.Linear(2, 50, init="kaiming"),
    nn.ReLU(),
    nn.Linear(50, 1, init="xavier"),
    nn.Sigmoid(),
)

x, y = make_moons(n_samples=513, noise=0.1, random_state=42)
y = y.reshape(-1, 1)

train()