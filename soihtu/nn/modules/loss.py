import numpy as np

class BCELoss:
    """
        Used for binary or multilabel classification
    """

    def __call__(self, y_prob, y):
        assert y.shape == y_prob.shape

        epsilon = 1e-7
        self.y_prob = np.clip(y_prob, epsilon, 1 - epsilon)
        self.y = y

        loss = -np.mean(y * np.log(self.y_prob) + (1 - y) * np.log(1 - self.y_prob))
        return loss

    def backward(self):
        dL_dprob = - 1 / self.y.size * (self.y / self.y_prob - (1 - self.y) / (1 - self.y_prob))
        return dL_dprob

class CrossEntropyLoss:
    """
        Cross-entropy is used for classification in supervised learning. 
        It measures how much probability the model gave to the correct answer.
        Used for multiclass classification   
    """

    def __call__(self, y_prob, y):
        assert y.shape == y_prob.shape

        self.y_prob = y_prob
        self.y = y

        epsilon = 1e-7
        y_prob = np.clip(y_prob, epsilon, 1 - epsilon)
        loss = -np.mean(np.sum(y * np.log(y_prob), axis=-1))
        return loss