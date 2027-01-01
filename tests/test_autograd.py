import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

from soihtu import nn
from soihtu import optim
from soihtu.tensor import Tensor


def train(x, y, model, criterion, optimizer, epochs, verbose=True):
    accuracy = 0
    for i in range(epochs):
        optimizer.zero_grad()
        y_prob = model(x)
        loss = criterion(y_prob, y)
        loss.backward()
        optimizer.step()

        accuracy = np.mean((y_prob.data > 0.5) == y) * 100
        if verbose:
            print(f"Iteration {i}, loss: {loss.data:.5f}, accuracy: {accuracy:.2f}%")
    print(f"Train accuracy: {accuracy:.2f}%")
    

def eval(x, y, model):
    # remember no_grad
    y_prob = model(x)
    accuracy = np.mean((y_prob.data > 0.5) == y) * 100
    print(f"Test accuracy: {accuracy:.2f}%")


np.random.seed(42)
model = nn.Sequential(
    nn.Linear(2, 50, init="kaiming"),
    nn.ReLU(),
    nn.Linear(50, 1, init="xavier"),
    nn.Sigmoid(),
)

epochs = 200
lr = 1
criterion = nn.BCELoss()
optimizer = optim.SGD(model.parameters(), lr=lr)
x, y = make_moons(n_samples=500, noise=0.2, random_state=42)

X_train, X_test, y_train, y_test = train_test_split(
    x, y,
    test_size=0.2,
    random_state=42,
)
y_train = y_train.reshape(-1, 1)
y_test = y_test.reshape(-1, 1)

train(Tensor(X_train), y_train, model, criterion, optimizer, epochs, False)
eval(Tensor(X_test), y_test, model)

# Train accuracy: 97.50%
# Test accuracy: 98.00%