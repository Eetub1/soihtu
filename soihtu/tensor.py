"""
    The base version of this class is shamelessly copied from Andrej Karpathy's micrograd :)
    I have added my own methods and logic to make it work with my library.
"""

import numpy as np

def unbroadcast(arr, target_shape):
    """
        Helper that undoes numpy broadcasting.
        The arr is summed down so that it has a shape of target_shape
    """

    # first remove unnecessary dimensions
    while len(arr.shape) > len(target_shape):
        arr = np.sum(arr, axis=0)

    # make arr the right shape
    for i in range(len(arr.shape)):
        if target_shape[i] == 1 and arr.shape[i] != 1:
            arr = np.sum(arr, axis=i, keepdims=True)

    return arr


class Tensor:
    __array_ufunc__ = None # tell numpy not to handle things by itself

    def __init__(self, data, inputs=()):
        self.data = np.asarray(data, dtype=float)
        self.grad = np.zeros_like(self.data)
        self.backward_local = lambda: None # leaf nodes have an empty function
        self.prev = set(inputs)

    def item(self):
        return self.data

    def __add__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data + other.data, (self, other))

        def backward_local():
            self.grad += unbroadcast(out.grad, self.data.shape)
            other.grad += unbroadcast(out.grad, other.data.shape)
        out.backward_local = backward_local

        return out

    def __mul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data * other.data, (self, other))

        def backward_local():
            self.grad += unbroadcast(other.data * out.grad, self.data.shape)
            other.grad += unbroadcast(self.data * out.grad, other.data.shape)
        out.backward_local = backward_local

        return out

    def __pow__(self, other):
        out = Tensor(self.data**other, (self,))

        def backward_local():
            self.grad += (other * self.data**(other-1)) * out.grad
        out.backward_local = backward_local

        return out

    def sigmoid(self):
        out = Tensor(1 / (1 + np.exp(-self.data)), (self,))

        def backward_local():
            self.grad += out.data * (1 - out.data) * out.grad
        out.backward_local = backward_local

        return out

    def relu(self):
        out = Tensor(np.maximum(0, self.data), (self,))

        def backward_local():
            self.grad += (out.data > 0) * out.grad
        out.backward_local = backward_local

        return out

    def backward(self):
        topo = []
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v.prev:
                    build_topo(child)
                topo.append(v)
        build_topo(self)

        # this needs to be initialized to 1.0 because the gradient of loss
        # with respect to loss itself is just 1.0
        self.grad = np.ones_like(self.data)
        for v in reversed(topo):
            v.backward_local()

    def clip(self, low, high):
        out = Tensor(np.clip(self.data, low, high), (self,))

        def backward_local():
            local_grad = (self.data > low) & (self.data < high)
            self.grad += local_grad * out.grad
        out.backward_local = backward_local

        return out

    def mean(self):
        out = Tensor(np.mean(self.data), (self,))

        def backward_local():
            local_grad = 1 / self.data.size
            self.grad += local_grad * out.grad
        out.backward_local = backward_local

        return out

    def log(self):
        out = Tensor(np.log(self.data), (self,))

        def backward_local():
            self.grad += 1.0 / self.data * out.grad
        out.backward_local = backward_local

        return out

    def exp(self):
        exps = np.exp(self.data)
        out = Tensor(exps, (self, ))

        def backward_local():
            self.grad += exps * out.grad
        out.backward_local = backward_local

        return out

    def sum(self, axis=None, keepdims=True):
        out = Tensor(np.sum(self.data, axis=axis, keepdims=keepdims), (self, ))
        
        def backward_local():
            self.grad += 1 * out.grad
        out.backward_local = backward_local

        return out

    def __matmul__(self, other): # self @ other
        out = Tensor(self.data @ other.data, (self, other))

        # Debug example
        # (500, 2) @ (2, 50) -> (500, 50)
        # out.grad.shape = (500, 50)
        # self.grad should be of shape (500, 2)
        # out.grad should be of shape (2, 50)

        def backward_local():
            # TODO this won't work if arrays are 3d
            self.grad += out.grad @ other.data.T
            other.grad += self.data.T @ out.grad
        out.backward_local = backward_local

        return out

    @property
    def shape(self):
        return self.data.shape

    def __neg__(self): # -self
        return self * -1

    def __radd__(self, other): # other + self
        return self + other

    def __sub__(self, other): # self - other
        return self + (-other)

    def __rsub__(self, other): # other - self
        return other + (-self)

    def __rmul__(self, other): # other * self
        return self * other

    def __truediv__(self, other): # self / other
        return self * other**-1

    def __rtruediv__(self, other): # other / self
        return other * self**-1