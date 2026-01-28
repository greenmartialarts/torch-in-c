import torch
import math

def fft(x):
    # Very basic DFT implementation for 1D tensors
    data = x.tolist()
    n = len(data)
    real = []
    imag = []
    for k in range(n):
        r = 0
        i = 0
        for t in range(n):
            angle = 2 * math.pi * k * t / n
            r += data[t] * math.cos(angle)
            i -= data[t] * math.sin(angle)
        real.append(r)
        imag.append(i)
    # Returns real and imag parts as separate tensors for simplicity
    return torch.tensor(real), torch.tensor(imag)
