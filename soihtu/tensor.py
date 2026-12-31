"""
    The base version of this class is shamelessly copied from Andrej Karpathy's micrograd :)
"""

import numpy as np

class Tensor:

    def __init__(self, data, children=()):
        self.data = np.asarray(data, dtype=float)
        self.grad = np.zeros_like(self.data)
        self.backward_local = lambda: None # leaf nodes have an empty function
        self.prev = set(children)

    def __add__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data + other.data, (self, other))

        def backward_local():
            self.grad += out.grad
            other.grad += out.grad
        out.backward_local = backward_local

        return out

    def __mul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data * other.data, (self, other))

        def backward_local():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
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

        self.grad = 1
        for v in reversed(topo):
            v.backward_local()

    def clip(self, epsilon):
        out = Tensor(np.clip(self.data, epsilon, 1 - epsilon))

        def backward_local():
            # TODO
            pass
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

    def __matmul__(self, other): # self @ other
        return Tensor(self.data @ other.data)