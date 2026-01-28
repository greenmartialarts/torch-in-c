import torch

class Module:
    def __init__(self):
        # Use __dict__ directly to avoid recursion or interception during init
        self.__dict__['_parameters'] = {}
        self.__dict__['_modules'] = {}

    def __setattr__(self, name, value):
        if isinstance(value, torch.Tensor):
            if getattr(value, 'requires_grad', False):
                self._parameters[name] = value
        elif isinstance(value, Module):
            self._modules[name] = value

        super().__setattr__(name, value)

    def parameters(self):
        for param in self._parameters.values():
            yield param
        for module in self._modules.values():
            yield from module.parameters()

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def forward(self, *args, **kwargs):
        raise NotImplementedError

class Linear(Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = torch.tensor([0.1] * (in_features * out_features), requires_grad=True, shape=[in_features, out_features])

    def forward(self, x):
        return x @ self.weight
