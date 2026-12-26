import numpy as np
from sklearn.datasets import make_moons

from soihtu import nn

class NeuralNetwork:

    def __init__(self):
        self.l1      = nn.Linear(2, 50, init="kaiming")
        self.relu    = nn.ReLU()
        self.l2      = nn.Linear(50, 1, init="xavier")
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.l1(x)
        x = self.relu(x)
        x = self.l2(x)
        x = self.sigmoid(x)
        return x


def train():
    epochs = 1

    for i in range(epochs):
        # forward pass
        y_pred = model.forward(x)
        print("Predictions: ", y_pred)

        # calculate loss
        loss = nn.binary_cross_entropy(y_pred, y)
        
        # calculate gradients
        # model.backward() ??

        # update weights

model = NeuralNetwork()
x, y = make_moons(n_samples=10, noise=0.1, random_state=42)
y = y.reshape(-1, 1)

print(x.shape)
print(y.shape)

train()