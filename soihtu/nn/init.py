import numpy as np
import math

def xavier_normal(in_f, out_f):
    std = math.sqrt(2 / (in_f + out_f))
    return np.random.randn(in_f, out_f) * std

def kaiming_normal(in_f, out_f):
    std = math.sqrt(2 / (in_f))
    return np.random.randn(in_f, out_f) * std

def default(in_f, out_f):
    bound = 1 / math.sqrt(in_f)
    return np.random.uniform(-bound, bound, size=(in_f, out_f))