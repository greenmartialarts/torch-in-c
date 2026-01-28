import torch
import torch.nn as nn
import torch.optim as optim

def test_training():
    # Simple model: y = x @ w
    # x is [1, 2], weight is [2, 1]
    model = nn.Linear(2, 1)
    # model.weight is [0.1, 0.1]

    optimizer = optim.SGD(model.parameters(), lr=0.1)

    # Input
    x = torch.tensor([1.0, 2.0], shape=[1, 2])

    # Forward
    output = model(x)
    # output = 1.0 * 0.1 + 2.0 * 0.1 = 0.3
    print(f"Initial output: {output}")

    optimizer.zero_grad()
    output.backward()

    # d_output/d_weight = x = [1.0, 2.0]
    print(f"Weight before step: {model.weight}")
    optimizer.step()
    print(f"Weight after step: {model.weight}")

    # new_weight = 0.1 - 0.1 * [1.0, 2.0] = [0.0, -0.1]
    w_list = model.weight.tolist()
    assert abs(w_list[0] - 0.0) < 1e-5
    assert abs(w_list[1] - (-0.1)) < 1e-5

    print("Training iteration test passed!")

if __name__ == "__main__":
    test_training()
