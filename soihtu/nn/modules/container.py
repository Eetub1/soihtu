from soihtu import nn

class Sequential:

    def __init__(self, *layers):
        self.layers = layers

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def backward(self, grads):
        # grads come from the loss function
        for layer in reversed(self.layers):
            grads = layer.backward(grads)
        return grads

    def parameters(self):
        params = []
        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                params.append(layer.weight)
                if layer.bias is not None:
                    params.append(layer.bias)
        return params