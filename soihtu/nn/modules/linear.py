import numpy as np
from ..init import kaiming_normal, xavier_normal, default
from ...tensor import Tensor

class Linear():

    def __init__(self, in_f, out_f, bias=True, init="default"):
        self.in_f = in_f
        self.out_f = out_f

        if init == "kaiming":
            self.weight = Tensor(kaiming_normal(in_f, out_f))
        elif init == "xavier":
            self.weight = Tensor(xavier_normal(in_f, out_f))
        else:
            self.weight = Tensor(default(in_f, out_f))

        self.bias = Tensor(np.zeros(out_f)) if bias else None

    def __call__(self, x):
        assert x.shape[1] == self.weight.data.shape[0]

        out = x @ self.weight
        if self.bias is not None:
            out = out + self.bias # can't use += unless overloaded with __iadd__
        return out