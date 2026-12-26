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
        y_prob = model.forward(x)
        # print("Predicted probabilities: ", y_prob)

        # calculate loss
        loss = nn.binary_cross_entropy(y_prob, y)
        # print(y.shape)
        
        # calculate gradients
        # clip y_prob so there is no division by zero accidentally
        epsilon = 1e-7
        y_prob = np.clip(y_prob, epsilon, 1 - epsilon)
        dLdBCE = - 1 / y.shape * (y / y_prob - (1 - y) / (1 - y_prob)) 

        # update weights TODO

model = NeuralNetwork()
x, y = make_moons(n_samples=10, noise=0.1, random_state=42)
y = y.reshape(-1, 1)

print(x.shape)
print(y.shape)

train()