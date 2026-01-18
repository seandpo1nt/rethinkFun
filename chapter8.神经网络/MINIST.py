import torch
from torch.utils.data import DataLoader, Dataset

class MINIST_Dataset(Dataset):
    def __init__(self,file_path):
        self.file_path = file_path
        self.images,self.labels = self._read_file()
        self.mean = torch.tensor(self.images,dtype=torch.float32).mean()
        self.std = torch.tensor(self.images,dtype=torch.float32).std()
    
    def _read_file(self):
        images = []
        labels = []
        with open(self.file_path,'r') as f:
            next(f) # 跳过标题行
            for line in f:
                line = line.strip("\n")
                items = line.split(",")
                labels.append(items[0])
                images.append([float(item) for item in items[1:]])
        return images,labels
    
    def __getitem__(self, index):
        image,label=self.images[index],self.labels[index]
        image = torch.tensor(image)
        # 归一化
        image = image / 255.0
        # 标准化
        image = (image- self.mean) / self.std
        label = torch.tensor(label)
        return image,label

    def __len__(self):
        return len(self.images)


# 函数定义
def relu(x):
    return torch.clamp(x,min=0)

def relu_grad(x):
    return (x>0).float() # 导数为浮点型的0或-1

def softmax(x):
    x_exp = torch.exp(x - x.max(dim=1, keepdim=True).values)
    return x_exp / x_exp.sum(dim=1, keepdim=True)

def cross_entropy(pred,labels):
    N = pred.shape[0]
    one_hot = torch.zeros_like(pred)
    one_hot[torch.arange(N),labels] = 1 # 生成label的one-hot编码
    loss = - (one_hot * torch.log(pred+ 1e-8)).sum() / N # 计算平均loss
    return loss, one_hot


batch_size = 64
train_dataset = MINIST_Dataset(r"D:\Course\rethinkFun\chapter8.神经网络\mnist_train.csv")
train_loader = DataLoader(train_dataset,batch_size=batch_size,shuffle=True)
test_dataset = MINIST_Dataset(r"D:\Course\rethinkFun\chapter8.神经网络\mnist_test.csv")
test_loader = DataLoader(test_dataset,batch_size=batch_size,shuffle=True)

lr = 0.1
epochs = 10
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 定义神经网络
layer_size = [28*28,128,128,128,64,10]
# 手动初始化参数
weights = []
biases = []
for in_size, out_size in zip(layer_size[:-1],layer_size[1:]):
    w = torch.randn(in_size,out_size,device=device) * torch.sqrt(torch.tensor(2/in_size))
    b = torch.zeros(out_size,device=device)
    weights.append(w)
    biases.append(b)

for epoch in range(epochs):
    total_loss = 0
    for images, labels in train_loader:
        x = images.to(device)
        y = labels.to(device)
        N = x.shape[0]

        # 前向传播
        activations = [x]
        pre_acts = []
        for w,b in zip(weights[:-1],weights[1:]):
            z = activations[-1] @ w + b
            pre_acts.append(z)
            a = relu(z)
            activations.append(a)
        
        # 输出层
        z_out = activations[-1] @ weights[-1] + biases[-1]
        pre_acts.append(z_out)
        y_pred = softmax(z_out)


        # 损失
        loss, one_hot = cross_entropy(y_pred,y)
        total_loss += loss.item()

        # 反向传播
        grads_w = [None] * len(weights)
        grads_b = [None] * len(biases)
        # 输出层梯度
        dL_dz = (y_pred - one_hot) / N
        grads_w[-1] = activations[-1].t() @ dL_dz
        grads_b[-1] = dL_dz.sum(dim=0)
        # 隐藏层梯度
        for i in range(len(weights)):
            dL_dz = dL_dz @ weights[i+1].t() * relu_grad(pre_acts[i])
            grads_w[i] = activations[i].t() @ dL_dz
            grads_b[i] = dL_dz.sum(dim=0)
        
        # 更新参数
        with torch.no_grad():
            for i in range(len(weights)):
                weights[i] -= lr * grads_w[i]
                biases[i]  -= lr * grads_b[i]

    avg_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.4f}")

# 测试
with torch.no_grad():
    correct = 0
    total = 0
    for images, labels in test_loader:
        x = images.view(-1, layer_sizes[0]).to(device)
        y = labels.to(device)
        a = x
        for W, b in zip(weights[:-1], biases[:-1]):
            a = relu(a @ W + b)
        logits = a @ weights[-1] + biases[-1]
        preds = logits.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)
    print(f"Test Accuracy: {correct/total*100:.2f}%")