
import torch
from torch.utils.tensorboard import SummaryWriter

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 模拟数据生成
x = torch.rand((100,3))
weights = torch.tensor([[1.1],[2.2],[3.3]])
bias = torch.tensor(4.4)
y = x @ weights + bias + 0.1*torch.randn((100,1))
x=x.to(device=device)
y=y.to(device=device)

# 模型
# tensorboard --logdir=D:\Course\rethinkFun\chapter6.tensor
writer = SummaryWriter(log_dir=r"D:\Course\rethinkFun\chapter6.tensor")

# 训练
# 初始化
w = torch.rand((3,1),requires_grad=True,device=device)
b = torch.rand((1,),requires_grad=True,device=device)
epoch = 10000
lr = 0.003

for i in range(epoch):
    pred_y = x @ w + b
    loss = torch.sum(torch.square(y-pred_y)) / len(y)
    print(f"loss：{loss.item()}")
    writer.add_scalar("loss/train",loss.item(),i)
    loss.backward()

    with torch.no_grad():
        w -= lr * w.grad
        b -= lr * b.grad

    w.grad.zero_()
    b.grad.zero_()

print("训练后的权重 w:", w)
print("训练后的偏置 b:", b)
    