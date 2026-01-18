import torch

x1 = [10,20,25,28,30,35,40]
x2 = [3,3,3,2.5,2,2.5,2.5]
y = [60,85,100,120,140,145,163]
x = [[x1,x2] for x1,x2 in zip(x1,x2)]
y = torch.tensor(y,dtype=torch.float32)
x = torch.tensor(x,dtype=torch.float32)

# mean = torch.mean(x,dim=0)
# std = torch.std(x,dim=0)
# x = x-mean / std

# 线性函数的假设为y=w0+w1x1+w2x2

w = [[0],[0]]
b = 0
w = torch.tensor(w,dtype=torch.float32)
lr = 0.0001
epochs = 10000

for epoch in range(epochs):

    output = x @ w + b
    total_loss = torch.sum(torch.square(output-y))/7


    grad_0= 2* sum(output-y) / 7
    grad_1= 2* sum((output-y)* x[:,0]) / 7
    grad_2= 2* sum((output-y)* x[:,1]) / 7

    b -= lr*grad_0
    w[0] -= lr*grad_1
    w[1] -= lr*grad_2
    
    if epoch %1000 == 0:
        print(f"loss: {total_loss}")

print(f"w0:{b},w1:{w[0]},w2{w[1]}")



