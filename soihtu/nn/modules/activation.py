import numpy as np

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
        # TODO make a new version
        exps = np.exp(x - max(x)) # numerical stability trick to minus the max value
        return exps / np.sum(exps)

# TODO multilabel activation function