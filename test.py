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

    def backward(self, grads):
        # grads come from loss function
        grads = self.sigmoid.backward(grads)
        grads = self.l2.backward(grads)
        grads = self.relu.backward(grads)
        self.l1.backward(grads)

    def update(self, lr):
        self.l1.weight -= lr * self.l1.weight_grad
        model.l1.bias -= lr * self.l1.bias_grad
        model.l2.weight -= lr * self.l2.weight_grad
        model.l2.bias -= lr * self.l2.bias_grad


def train():
    epochs = 50
    lr = 0.1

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

# accuracy with automatic backprop: 86.55%

model = NeuralNetwork()
x, y = make_moons(n_samples=513, noise=0.1, random_state=42)
y = y.reshape(-1, 1)

train()