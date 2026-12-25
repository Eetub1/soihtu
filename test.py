import numpy as np
from soihtu import nn

class NeuralNetwork:

    def __init__(self):
        self.l1      = nn.Linear(10, 20, init="kaiming")
        self.relu    = nn.ReLU()
        self.l2      = nn.Linear(20, 2, init="xavier")
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.l1(x)
        x = self.relu(x)
        x = self.l2(x)
        x = self.sigmoid(x)
        return x

net = NeuralNetwork()
x = np.random.randn(10)
print(net.forward(x))