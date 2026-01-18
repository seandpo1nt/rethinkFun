import torch 
from torch.utils.tensorboard import SummaryWriter

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
x1 = [2,3,2,1,4]
x2 = [1000,2000,500,800,3000]
y = [[19],[31],[14],[15],[43]]
x = list(zip(x1,x2))

x = torch.tensor(x,dtype=torch.float32,device=device)
y = torch.tensor(y,dtype=torch.float32,device=device)

mean = torch.mean(x,dim=0)
std = torch.std(x,dim=0)
x = (x-mean) / std

writer = SummaryWriter(log_dir=r"D:\Course\rethinkFun\chapter6.tensor")

# 参数初始化
w = torch.ones((2,1),requires_grad=True,device=device)
b = torch.ones((1,),requires_grad=True,device=device)

epoch = 2000
lr = 0.1

for i in range(epoch):
    pred_y = x @ w + b
    loss = torch.mean(torch.square(pred_y-y))

    print(f"epoch {i}: loss={loss.item()}")
    writer.add_scalar("loss/train",loss,i)

    loss.backward()
    print("w.grad", w.grad.tolist())

    with torch.no_grad():
        w -= lr * w.grad
        b -= lr * b.grad
    
    w.grad.zero_()
    b.grad.zero_()


# 采集新数据进行预测
new_x = torch.tensor([3,2500],dtype=torch.float32,device=device)
new_x = (new_x-mean) / std
output = new_x @ w + b
print("Predict:",output.item())

print(f"w: {w.tolist()}")
print(f"b: {b.item()}")