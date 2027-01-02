import numpy as np
from soihtu.tensor import Tensor

class ReLU:

    def __call__(self, x):
        return x.relu()

class Sigmoid:
    """
        Sigmoid is mostly used for binary classification
    """

    def __call__(self, x):
        return x.sigmoid()

class Softmax:
    """
        Softmax is used for multiclass classification
    """

    def __call__(self, x):
        max_val = Tensor(np.max(x.data)) # a single value wrapped in tensor
        exps = (x - max_val).exp() # numerical stability trick to minus the max value
        return exps / exps.sum(axis=1, keepdims=True)

# TODO multilabel activation function