import torch
from torch import nn, optim

#### Training data, model will be prompted on this, loss is calculated, then weights are adjusted to minimize loss
X = torch.tensor([
    [0.0, 0.0],
    [0.0, 1.0],
    [1.0, 0.0],
    [1.0, 1.0]
])

#### Ground truth, used to calculate the loss of the model
y = torch.tensor([
    [0.0],
    [1.0],
    [1.0],
    [1.0]
])

#### Model definition
model = nn.Sequential(
    nn.Linear(2, 2), #Input layer, no activation, just pass values to next layer
    nn.Linear(2, 2), #Hidden layer, ReLU activation
    nn.ReLU(),
    nn.Linear(2, 1)  # Output layer, linear / no activation at all (since activation is usually only reserved for hidden layers, I believe)
)

print(model(X)) # infer

loss_function = nn.MSELoss() # Mean squared error loss calculation; very simple
optimizer = optim.SGD(model.parameters(), lr=0.03) # Use gradient descent on all of the model's params with a learning rate of 0.03

#### Train
for _ in range(100000):
    print(_)
    optimizer.zero_grad() #clear previous gradients, pytorch stores them by default

    inference = model(X) # X is the xor data, so prompt the model on that

    loss = loss_function(inference, y) #loss of the model compared to y, y = ground truth based on the inference from earlier

    loss.backward() #calculate the gradients

    optimizer.step() #apply the gradients to the model weights to 'step' them in the right direction

print(model(X)) # infer again, after the training loop

print("\n\n\n\n")
print(y) #ground truth, useful to compare output with this at the end
print("loss:", loss_function(model(X), y)) #same thing here, just nice to see