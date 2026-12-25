import numpy as np

from soihtu.nn.modules import Linear

linear = Linear(5, 5)
x = np.random.randn(5)
y = linear(x)
print(y)