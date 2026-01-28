import time
import torch
import torch.nn as nn
import torch.optim as optim

def benchmark_matmul(N=64):
    data = [1.0] * (N * N)
    a = torch.tensor(data, shape=[N, N])
    b = torch.tensor(data, shape=[N, N])
    start = time.time()
    for _ in range(100):
        c = a @ b
    end = time.time()
    return end - start

def benchmark_training(N=64):
    model = nn.Linear(N, N)
    optimizer = optim.SGD(model.parameters(), lr=0.01)
    x = torch.tensor([1.0]*N, shape=[1, N])
    start = time.time()
    for _ in range(100):
        optimizer.zero_grad()
        out = model(x)
        out.backward()
        optimizer.step()
    end = time.time()
    return end - start

if __name__ == "__main__":
    N = 64
    print(f"Benchmarking our 'torch' implementation (N={N}):")

    t_m = benchmark_matmul(N)
    print(f"  Matrix Multiplication ({N}x{N}) x 100 times: {t_m:.4f}s")

    t_t = benchmark_training(N)
    print(f"  Training Iteration ({N}->{N}) x 100 times: {t_t:.4f}s")
