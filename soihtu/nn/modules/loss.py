import numpy as np

def binary_cross_entropy(y_pred, y):
    """
        Use for binary or multilabel classification
    """
    
    assert y.shape == y_pred.shape
    epsilon = 1e-7
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    loss = -np.mean(y * np.log(y_pred) + (1 - y) * np.log(1 - y_pred))
    return loss

def cross_entropy(y_pred, y):
    """
        Cross-entropy is used for classification in supervised learning. 
        It measures how much probability the model gave to the correct answer.
        Use this for multiclass classification   
    """

    assert y.shape == y_pred.shape
    epsilon = 1e-7
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    loss = -np.mean(np.sum(y * np.log(y_pred), axis=-1))
    return loss

