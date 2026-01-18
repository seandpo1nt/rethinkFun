# 数据的Label
# 样本的特征值
Label = [[10, 3], [20, 3], [25, 3], [28, 2.5], [30, 2], [35, 2.5], [40, 2.5]]
# 样本对应的实际值
y = [60, 85, 100, 120, 140, 145, 163]

# 参数初始化
w = [0.0,0.0,0.0] # 参数的初始值
lr = 1e-4 #学习率
num_iteration = 10000 # 训练迭代的次数，也是梯度下降的次数，参数更新的次数

# 梯度下降
for i in range(num_iteration):
    # 在该组参数下的预测值集合
    y_pred = [w[0]+w[1]*x[0]+w[2]*x[1] for x in Label]
    # 计算损失函数：（预测值集合-真实值集合）的加权 // 样本量
    loss = sum(((y_pred[index]-y[index])** 2 for index in range(len(y))))//len(y)
    # 计算梯度
    grad_w0 = 2 * sum(((y_pred[index]-y[index])for index in range(len(y)))) // len(y)
    grad_w1 = 2 * sum(((y_pred[index]-y[index]) * Label[index][0] for index in range(len(y)))) // len(y)
    grad_w2 = 2 * sum(((y_pred[index]-y[index]) * Label[index][1] for index in range(len(y)))) // len(y)

    # 迭代更新参数 
    # - lr*grad_w0 为步长，w新0=w旧0+移动的步长
    w[0] = w[0]  - lr*grad_w0
    w[1] = w[1]  - lr*grad_w1
    w[2] = w[2]  - lr*grad_w2

    # 打印损失函数，分轮数打印
    if i % 100 == 0:
        print("Iteration {}: Loss = {}",i,loss)

print("Final parameters: w0 = {}, w1 = {}, w2 = {}",w[0],w[1],w[2])


