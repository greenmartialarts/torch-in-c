import torch
import math

class Normal:
    def __init__(self, loc, scale):
        self.loc = loc
        self.scale = scale

    def sample(self, sample_shape=None):
        # Very simplistic: returns just the loc for now, or could use random.gauss
        import random
        if sample_shape is None:
            return torch.tensor([random.gauss(self.loc, self.scale)])
        size = 1
        for s in sample_shape: size *= s
        data = [random.gauss(self.loc, self.scale) for _ in range(size)]
        return torch.tensor(data, shape=sample_shape)

    def log_prob(self, value):
        # (1/sqrt(2*pi*sigma^2)) * exp(-(x-mu)^2 / (2*sigma^2))
        data = value.tolist()
        res = []
        for x in data:
            lp = -0.5 * math.log(2 * math.pi) - math.log(self.scale) - 0.5 * ((x - self.loc) / self.scale)**2
            res.append(lp)
        return torch.tensor(res)
