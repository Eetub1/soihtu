import numpy as np
from sklearn.datasets import make_moons
from soihtu import nn

"""
    Train a simple binary classification neural network with backpropagation done by hand
"""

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
        # grads = self.sigmoid.backward(grads)
        # grads = self.l2.backward(grads)
        # grads = self.relu.backward(grads)
        # grads = self.l1.backward(grads)
        pass
        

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
        loss_grads_auto = criterion.backward()
        sigmoid_grads_auto = model.sigmoid.backward(loss_grads_auto)
        l2_grads_auto = model.l2.backward(sigmoid_grads_auto)
        relu_grads_auto = model.relu.backward(l2_grads_auto)
        model.l1.backward(relu_grads_auto)

        # How probabilities from sigmoid affect the loss
        epsilon = 1e-7 # clip y_prob so there is no division by zero
        y_prob = np.clip(y_prob, epsilon, 1 - epsilon)
        dL_dprob = - 1 / y.size * (y / y_prob - (1 - y) / (1 - y_prob))

        # How layer 2 preactivations (z_2) affect the loss
        dprob_dz2 = y_prob * (1 - y_prob)
        dL_dz2 = dL_dprob * dprob_dz2

        # How layer 2 weights and bias affect the loss
        dz2_dw2 = model.l2.input
        dL_dw2 = dz2_dw2.T @ dL_dz2
        dL_db2 = np.sum(dL_dz2, axis=0)

        # How ReLU activations affect the loss
        dL_da1 = dL_dz2 @ model.l2.weight.T

        # How layer 1 weights and bias affect the loss
        da_dz1 = model.relu.input > 0 # ReLU's derivative 
        dL_dz1 = dL_da1 * da_dz1

        dz1_dw1 = model.l1.input
        dL_dw1 = dz1_dw1.T @ dL_dz1
        dL_db1 = np.sum(dL_dz1, axis=0)

        if not np.allclose(loss_grads_auto, dL_dprob):
            print("dL_dprob differs")

        if not np.allclose(sigmoid_grads_auto, dL_dz2):
            print("dL_dz2 differs")

        # Layer 2
        if not np.allclose(model.l2.weight_grad, dL_dw2):
            print("dL_dw2 differs")
        if not np.allclose(model.l2.bias_grad, dL_db2):
            print("dL_db2 differs")
        if not np.allclose(l2_grads_auto, dL_da1):
            print("dL_da1 differs")

        # ReLU
        if not np.allclose(relu_grads_auto, dL_dz1):
            print("dL_dz1 differs")

        # Layer 1
        if not np.allclose(model.l1.weight_grad, dL_dw1):
            print("dL_dw1 differs")
        if not np.allclose(model.l1.bias_grad, dL_db1):
            print("dL_db1 differs")

        # update weights
        model.l1.weight -= lr * dL_dw1
        model.l1.bias -= lr * dL_db1
        model.l2.weight -= lr * dL_dw2
        model.l2.bias -= lr * dL_db2


np.random.seed(42)

# accuracy with manual backprop: 86.55%

model = NeuralNetwork()
x, y = make_moons(n_samples=513, noise=0.1, random_state=42)

train()