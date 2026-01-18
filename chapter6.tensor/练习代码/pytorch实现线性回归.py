import os
import os.path as osp
import torch
from torch.utils.tensorboard import SummaryWriter

# 确保cuda可以使用
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

"""
意思就是:
1.我要模拟的问题模型是y= b + w1x1 + w2x2 + w3x3 
2.样本的特征值和对应标签都是我通过预设模拟的不然造不出来数据，为了真实一点我加了一点误差不然就直接得到答案了
3.最后要求这批样本最合适的参数
"""
# 生成（造）数据:inputs是模拟的样本特征值，targets是模拟的真实值即Label
inputs = torch.rand((10000,3))
weight = torch.tensor([[1.1],[2.2],[3.3]])
bias = torch.tensor(4.4)
targets = inputs @ weight + bias + 0.1*torch.randn(10000,1)

# 创建一个SummaryWriter实例
cwd = os.getcwd()
writer = SummaryWriter(log_dir=cwd) #tensorboard --logdir=D:\Course\rethinkFun

"""
现在开始线性回归的训练流程:
初始化
计算预测值和损失函数
计算梯度
迭代更新
"""
# 初始化
w = torch.rand((3,1),requires_grad=True,device=device)
b = torch.rand((1,),requires_grad=True,device=device)

# 数据迁移至相同的设备
inputs = inputs.to(device)
targets = targets.to(device)

# 设置超参数
epoch = 20000
lr = 0.004

for i in range(epoch):

    #计算预测值序列：在参数为w时，每一个样本的特征值对应着的输出
    y_pred = inputs @ w + b
    loss = torch.mean(torch.square(y_pred-targets))
    # print("loss",loss.item())
    # 记录loss，三个参数分别是：tag,loss,第几步
    writer.add_scalar("loss/train",loss.item(),i)

    # 反向传播求梯度
    loss.backward()
    

    # 不需要跟踪梯度
    with torch.no_grad():
        w -= w.grad * lr
        b -= b.grad * lr
    
    # 梯度清0
    w.grad.zero_()
    b.grad.zero_()


print("训练后的权重 w:", w)
print("训练后的偏置 b:", b)