from soihtu import nn

class Sequential:

    def __init__(self, *layers):
        self.layers = layers

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        params = []
        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                params.append(layer.weight)
                if layer.bias is not None:
                    params.append(layer.bias)
        return params