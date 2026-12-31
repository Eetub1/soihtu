import numpy as np
from ...tensor import Tensor

class BCELoss:
    """
        Used for binary or multilabel classification
    """

    def __call__(self, y_prob, y):
        assert y.shape == y_prob.shape

        epsilon = 1e-7
        y_prob = y_prob.clip(epsilon, 1 - epsilon)
        loss = -(y * y_prob.log() + (1 - y) * (1 - y_prob).log()).mean()
        return loss

class CrossEntropyLoss:
    """
        Cross-entropy is used for classification in supervised learning. 
        It measures how much probability the model gave to the correct answer.
        Used for multiclass classification   
    """

    def __call__(self, y_prob, y):
        # TODO refactor
        assert y.shape == y_prob.shape

        self.y_prob = y_prob
        self.y = y

        epsilon = 1e-7
        y_prob = np.clip(y_prob, epsilon, 1 - epsilon)
        loss = -np.mean(np.sum(y * np.log(y_prob), axis=-1))
        return loss