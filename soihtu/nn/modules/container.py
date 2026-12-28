class Sequential:

    def __init__(self, *layers):
        self.layers = layers

    def forward(self, x):
        input = x
        for layer in self.layers:
            input = layer(input)
        return input


    def backward(self, grads):
        # grads come from the loss function
        for i in range(len(self.layers) - 1, -1, -1):
            layer = self.layers[i]
            grads = layer.backward(grads)

    # TODO: this should really be in an optimizer class
    def update(self, lr):
        # what if linear layer has no bias?

        self.layers[0].weight -= lr * self.layers[0].weight_grad
        self.layers[0].bias -= lr * self.layers[0].bias_grad
        self.layers[2].weight -= lr * self.layers[2].weight_grad
        self.layers[2].bias -= lr * self.layers[2].bias_grad