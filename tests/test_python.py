import torch

def test_basic():
    x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    y = torch.tensor([4.0, 5.0, 6.0], requires_grad=True)

    z = x * y + x
    print(f"z = {z}")

    z.backward()

    print(f"x.grad = {x.grad}")
    print(f"y.grad = {y.grad}")

    x_grad_list = x.grad.tolist()
    y_grad_list = y.grad.tolist()

    assert x_grad_list[0] == 5.0 # y[0] + 1 = 4 + 1 = 5
    assert y_grad_list[0] == 1.0 # x[0] = 1

    print("Python bindings test passed!")

if __name__ == "__main__":
    test_basic()
