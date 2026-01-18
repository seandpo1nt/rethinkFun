import torch
import time

# 确保gpu可以使用
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"using device: {device}")

# 生成随机矩阵
size = 1000 
A_cpu = torch.rand((size,size))
B_cpu = torch.rand((size,size))
# 将矩阵转移到GPU上
A_gpu = A_cpu.to(device=device)
B_gpu = B_cpu.to(device=device)


# 在cpu上计算矩阵乘法
start_cpu = time.time()
C_cpu = A_cpu @ B_cpu
end_cpu = time.time()
cpu_time = end_cpu-start_cpu

# 在gpu上计算矩阵乘法
start_gpu = time.time()
C_gpu = A_gpu @ B_gpu
end_gpu = time.time()
gpu_time = end_gpu-start_gpu

print(f"matrix size: \t {size} x {size}")
print(f"CPU time: \t {cpu_time:.6f} sec")
if torch.cuda.is_available():
    print(f"GPU time: \t {gpu_time:.6f} sec")
else:
    print("GPU is not available, skipping GPU test.")
