import torch
from torch.utils.tensorboard import SummaryWriter

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

inputs = torch.tensor([[2,1000],[3,2000],[2,500],[1,800],[4,3000]],dtype=torch.float32)
weight = torch.tensor([[2],[0.01]],dtype=torch.float32)
bias = torch.tensor(5)
targets = inputs @ weight + bias

#特征归一化
# inputs = inputs / torch.tensor([4,3000])

#特征标准化
mean = inputs.mean(dim=0)
std = inputs.std(dim=0)
inputs_normal = (inputs-mean)/std
inputs = inputs_normal

inputs = inputs.to(device=device)
targets = targets.to(device=device)



w = torch.ones((2,1),requires_grad=True,device=device)
b = torch.ones((1,),requires_grad=True,device=device)

epoch = 2000
lr = 0.1

for i in range(epoch):

    outputs = inputs @ w + b
    loss = torch.mean(torch.square(outputs-targets))


    loss.backward()

    if i%100 == 0:
        print(loss.item())
        print("w.grad", w.grad.tolist())

    with torch.no_grad():
        w -= lr*w.grad
        b -= lr*b.grad

    w.grad.zero_()
    b.grad.zero_()
print(f"w:{w},b:{b}")

mean = mean.to(device=device)
std = std.to(device=device)
new_input = torch.tensor([3,2500],device=device,dtype=torch.float32)
new_input = (new_input-mean)/std

# 预测
predict = new_input @ w + b
print(f"predict:{predict}")
