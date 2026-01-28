import torch

class Optimizer:
    def __init__(self, params, lr=0.01):
        self.params = list(params)
        self.lr = lr

    def step(self):
        raise NotImplementedError

    def zero_grad(self):
        for p in self.params:
            p.zero_grad()

class SGD(Optimizer):
    def step(self):
        for p in self.params:
            grad = p.grad
            if grad is not None:
                p_data = p.tolist()
                g_data = grad.tolist()
                new_data = [pv - self.lr * gv for pv, gv in zip(p_data, g_data)]
                p.update_data(new_data)
