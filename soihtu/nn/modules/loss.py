import numpy as np

def binary_cross_entropy(y_prob, y):
    """
        Use for binary or multilabel classification
    """
    
    assert y.shape == y_prob.shape
    epsilon = 1e-7
    y_prob = np.clip(y_prob, epsilon, 1 - epsilon)
    loss = -np.mean(y * np.log(y_prob) + (1 - y) * np.log(1 - y_prob))
    return loss

def cross_entropy(y_prob, y):
    """
        Cross-entropy is used for classification in supervised learning. 
        It measures how much probability the model gave to the correct answer.
        Use this for multiclass classification   
    """

    assert y.shape == y_prob.shape
    epsilon = 1e-7
    y_prob = np.clip(y_prob, epsilon, 1 - epsilon)
    loss = -np.mean(np.sum(y * np.log(y_prob), axis=-1))
    return loss

