import numpy as np

class Linear():

    def __init__(self, in_features, out_features, bias=True):
        self.in_features = in_features
        self.out_features = out_features
        self.weights = np.random.randn(in_features, out_features) # TODO: initialize some other way
        if bias:
            self.bias = np.random.rand(1)

    def __call__(self, x):
        out = x @ self.weights
        if self.bias:
            out += self.bias
        return out