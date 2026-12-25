import numpy as np

class ReLU:
    def __init__(self):
        pass

    def __call__(self, x):
        return np.maximum(0, x)


class Sigmoid:
    """
        Sigmoid is used for binary classification
    """
    
    def __init__(self):
        pass

    def __call__(self, x):
        return 1 / (1 + np.exp(-x))


class Softmax:
    """
        Softmax is used for multiclass classification
    """

    def __init__(self):
        pass

    def __call__(self, x):


# TODO multilabel activation function