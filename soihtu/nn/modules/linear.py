import numpy as np
import math
from ..init import kaiming_normal, xavier_normal, default

class Linear():

    def __init__(self, in_f, out_f, bias=True, init="default"):
        self.in_f = in_f
        self.out_f = out_f

        if init == "kaiming":
            self.weight = kaiming_normal(in_f, out_f)
        elif init == "xavier":
            self.weight = xavier_normal(in_f, out_f)
        else:
            self.weight = default(in_f, out_f)

        self.bias = np.zeros(out_f) if bias else None

    def __call__(self, x):
        assert x.shape[1] == self.weight.shape[0]
        self.input = x # save input for backward pass

        out = x @ self.weight
        if self.bias is not None:
            out += self.bias
        return out

    def backward(self, grads):
        self.weight_grad = self.input.T @ grads
        if self.bias is not None:
            self.bias_grad = np.sum(grads, axis=0)
        local_grad = grads @ self.weight.T
        return local_grad