import torch

# 函数为：f(x)=log(3x+4y)^2，求在点（1,1）处的梯度

x = torch.tensor(1,dtype=torch.float32,requires_grad=True)
y = torch.tensor(1,dtype=torch.float32,requires_grad=True)
u = 3*x + 4*y
v = torch.square(u)
z = torch.log(v)

# 反向传播求出来的函数在点(1,1)处的偏导数
z.backward()

print("x grad:\t",x.grad)
print("y grad:\t",y.grad)