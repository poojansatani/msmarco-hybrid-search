import time
import numpy as np
import torch

N = 4000

a = np.random.rand(N, N).astype(np.float32)
try:
    a.to("cuda")
except AttributeError as e:
    print("❌ NumPy:", e)

t_gpu = torch.from_numpy(a).to("cuda")
print("✅ Tensor kya che:", t_gpu.device)

try:
    t_gpu.numpy()
except TypeError as e:
    print("❌ GPU tensor -> NumPy:", e)

start = time.time()
np.matmul(a, a)
print(f"🐢 NumPy (CPU): {time.time() - start:.3f} sec")

torch.matmul(t_gpu, t_gpu)
torch.cuda.synchronize()
start = time.time()
torch.matmul(t_gpu, t_gpu)
torch.cuda.synchronize()
print(f"⚡ Torch (GPU): {time.time() - start:.3f} sec")
