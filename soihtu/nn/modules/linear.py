import numpy as np
import math
from ..init import kaiming_normal, xavier_normal, default
from ..parameter import Parameter

class Linear():

    def __init__(self, in_f, out_f, bias=True, init="default"):
        self.in_f = in_f
        self.out_f = out_f

        if init == "kaiming":
            self.weight = Parameter(kaiming_normal(in_f, out_f))
        elif init == "xavier":
            self.weight = Parameter(xavier_normal(in_f, out_f))
        else:
            self.weight = Parameter(default(in_f, out_f))

        self.bias = Parameter(np.zeros(out_f)) if bias else None

    def __call__(self, x):
        assert x.shape[1] == self.weight.data.shape[0]
        self.input = x # save input for backward pass

        out = x @ self.weight.data
        if self.bias is not None:
            out += self.bias.data
        return out

    def backward(self, grads):
        self.weight.grad = self.input.T @ grads
        if self.bias is not None:
            self.bias.grad = np.sum(grads, axis=0)
        local_grad = grads @ self.weight.data.T
        return local_grad