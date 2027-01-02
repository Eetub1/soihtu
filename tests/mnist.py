import numpy as np
import math
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

from soihtu import nn
from soihtu import optim
from soihtu.tensor import Tensor


def train(x, y, model, criterion, verbose=True):
    epochs = 10
    lr = 0.1
    optimizer = optim.SGD(model.parameters(), lr=lr)

    losses = []
    batch_size = 64

    rng = np.random.default_rng(seed=42)
    accuracy = 0
    for i in range(epochs):
        iters = math.ceil(x.shape[0] / batch_size)

        # shuffle the data for every epoch
        indices = rng.permutation(len(x.data))
        x = Tensor(x.data[indices])
        y = y[indices]

        y_probs_arr = []
        for j in range(iters):
            # construct minibatch
            x_batch = Tensor(x.data[j * batch_size : j * batch_size + batch_size, :])
            y_batch = y[j * batch_size : j * batch_size + batch_size]
            
            optimizer.zero_grad()
            y_prob = model(x_batch)
            y_probs_arr.append(y_prob.data)

            batch_loss = criterion(y_prob, y_batch)
            batch_loss.backward()
            optimizer.step()

        y_probs = (np.concatenate(y_probs_arr))
        loss = criterion(Tensor(y_probs), y)
        # accuracy = np.mean((y_probs > 0.5) == y) * 100
        losses.append(loss.data)
        if verbose:
            print(f"Epoch {i}, loss: {loss.data:.5f}, accuracy: {accuracy:.2f}%")
    print(f"Train accuracy: {accuracy:.2f}%")
    

def eval(x, y, model):
    # remember no_grad
    y_prob = model(x)
    # accuracy = np.mean((y_prob.data > 0.5) == y) * 100
    # print(f"Test accuracy: {accuracy:.2f}%")


criterion = nn.CrossEntropyLoss()
np.random.seed(42)
model = nn.Sequential(
    nn.Linear(784, 200, init="kaiming"),
    nn.ReLU(),
    nn.Linear(200, 100, init="kaiming"),
    nn.ReLU(),
    nn.Linear(100, 10, init="xavier"),
    nn.Softmax(),
)

try:
    mnist = np.load("mnist.npz")
    x, y = mnist["x"], mnist["y"]
except OSError:
    x, y = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False, parser="liac-arff")
    x = np.asarray(x)
    y = np.asarray(y).astype(int)
    np.savez("mnist.npz", x=x, y=y)

x = x / 255 # normalize pixel features to range 0-1
y = np.eye(10)[y] # one hot encoding for labels

X_train, X_test, y_train, y_test = train_test_split(
    x, y,
    test_size=0.2,
    random_state=42,
)

train(Tensor(X_train), y_train, model, criterion, True)
eval(Tensor(X_test), y_test, model)