import torch
import torch.nn as nn
from torch.utils.data import DataLoader,Dataset
import torch.optim as optim
import pandas as pd


class MINISTDataset(Dataset):
    def __init__(self,file_path):
        self.images,self.labels = self._read_file(file_path)
        self.mean = 0.1307
        self.std = 0.3081
    
    def _read_file(self,file_path):
        images= []
        labels=[]
        with open(file_path,'r') as f:
            next(f)
            for line in f:
                items= line.strip().split(",")
                images.append([float(x) for x in items[1:]])# 转换成可以计算得float
                labels.append(int(items[0]))#这里读取的都是文本，转换成可以交换bool值得整型int
        return images,labels
    
    def __getitem__(self, index):
        # 先转化，才能利用pytorch得张量运算做逐元素的数据处理，之前不用是因为有pandas
        image = torch.tensor(self.images[index])
        label = torch.tensor(self.labels[index])
        image = image / 255.0
        image = (image -self.mean) / self.std
        return image,label
    
    def __len__(self):
        return len(self.labels)
    
class NeuralNetwork(nn.Module):
    def __init__(self): # 不需要定义输入的特征的维度，因为图像是固定的像素为一个特征
        super().__init__()
        # self.layer_size = [28*28, 128, 128, 128, 64, 10] 
        self.model = nn.Sequential(
            nn.Linear(28*28,128),
            nn.ReLU(),
            nn.Linear(128,128),
            nn.ReLU(),
            nn.Linear(128,128),
            nn.ReLU(),
            nn.Linear(128,64),
            nn.ReLU(),
            nn.Linear(64,10),
        )

    def forward(self,x):
        return self.model(x)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

batch_size = 64
lr = 0.1
epochs = 10

train_dataset = MINISTDataset(r"D:\Course\rethinkFun\chapter8.神经网络\mnist_train.csv")
train_dataloader = DataLoader(train_dataset,batch_size=batch_size,shuffle=True)
test_dataset = MINISTDataset(r"D:\Course\rethinkFun\chapter8.神经网络\mnist_test.csv")
test_dataloader = DataLoader(test_dataset,batch_size=batch_size)

model = NeuralNetwork()
model = model.to(device=device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(),lr=lr)

model.train()
for epoch in range(epochs):
    total_loss=0
    for images,labels in train_dataloader:
        images = images.to(device)
        labels = labels.to(device)
        outputs = model(images)
        loss = criterion(outputs,labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
    avg_loss = total_loss / len(train_dataloader)
    print(f"Epoch:{epoch+1}/{epochs},Loss:{avg_loss:.4f}")

model.eval()
correct = 0
total = 0
with torch.no_grad():
    for images,labels in test_dataloader:
        images = images.to(device)
        labels = labels.to(device)
        outputs = model(images)
        preds = torch.argmax(outputs,1)
        correct += (preds==labels).sum().item()
        total += labels.size(0)
print(f"Test Accuracy: {100 * correct / total:.2f}%")

    


