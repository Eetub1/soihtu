import numpy as np

class ReLU:

    def __call__(self, x):
        self.input = x
        return np.maximum(0, x)


class Sigmoid:
    """
        Sigmoid is mostly used for binary classification
    """

    def __call__(self, x):
        return 1 / (1 + np.exp(-x))


class Softmax:
    """
        Softmax is used for multiclass classification
    """

    def __call__(self, x):
        exps = np.exp(x - max(x)) # numerical stability trick to minus the max value
        return exps / np.sum(exps)

# TODO multilabel activation function