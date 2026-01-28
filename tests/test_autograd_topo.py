import torch

def test_shared_node():
    x = torch.tensor([1.0], requires_grad=True)
    # y = x + x
    y = x + x
    print(f"y = {y}")
    y.backward()
    print(f"x.grad = {x.grad}")
    # dy/dx = 1 + 1 = 2
    assert x.grad.tolist()[0] == 2.0
    print("Shared node test passed!")

def test_diamond_graph():
    x = torch.tensor([1.0], requires_grad=True)
    # a = x * 2, b = x * 3
    # c = a + b
    # dc/dx = 2 + 3 = 5
    a = x * torch.tensor([2.0])
    b = x * torch.tensor([3.0])
    c = a + b
    c.backward()
    print(f"x.grad = {x.grad}")
    assert x.grad.tolist()[0] == 5.0
    print("Diamond graph test passed!")

if __name__ == "__main__":
    test_shared_node()
    test_diamond_graph()
