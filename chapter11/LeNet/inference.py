import os
import os.path as osp
import torch
import torch.nn as nn
from torchvision import datasets,transforms
from torch.utils.data import DataLoader,Dataset
import matplotlib.pyplot as plt
from PIL import Image

class SimpleCNN(nn.Module):
    def __init__(self):
        self.model = nn.Sequential(
            nn.Conv2d(in_channels=1,out_channels=6,kernel_size=5),
            nn.Tanh(),
            nn.AvgPool2d(kernel_size=2,stride=2),

            nn.Conv2d(in_channels=6,out_channels=16,kernel_size=5),
            nn.Tanh(),
            nn.AvgPool2d(kernel_size=2,stride=2),

            nn.Conv2d(in_channels=16,out_channels=120,kernel_size=5),
            nn.Flatten(),
            nn.Linear(120,84),
            nn.Tanh(),
            nn.Linear(84,10),
        )
    
    def forward(self,x):
        x = self.model(x)
        return x

class MNISTDataset(Dataset):
    def __init__(self,dir_path,transform=None):
        self.samples = self._load_data(dir_path)
        self.transform = transform

    def _load_data(self,dir_path):
        samples = []
        for fname in os.listdir(dir_path):
            if not fname.lower().endswith((".jpg",".jpeg",".png")):
                continue
            label = int(osp.splitext(fname)[0].split("_")[-1].strip())
            file_abspath = osp.join(dir_path,fname)
            try:
                with Image.open(file_abspath) as img:
                    img.verify()
            except Exception as e:
                print(e)
            samples.append((file_abspath,label))
        return samples
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, index):
        file_abspath,label=self.samples[index]
        with Image.open(file_abspath) as img:
            img = img.convert("L")
            img = img.resize((28,28))
            if self.transform:
                img = self.transform(img)
        return img,label
        
        


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = SimpleCNN().to(device)
check= model.load_state_dict(torch.load(r".\chapter11\output\best_model.pth"))
print(check)
model.eval()

transform = transforms.Compose([
    transforms.Pad(2,fill=0),
    transforms.ToTensor(),
    transforms.Lambda(lambda x: 1 - x),
    transforms.Normalize((0.1307,),(0.3081,))
])

# test_dataset = datasets.MNIST(root=".\dataSet",download=False,train=False,transform=transform)
dir_path = r"D:\Course\rethinkFun\chapter11.经典卷积神经网络\test"
test_dataset = MNISTDataset(dir_path=dir_path,transform=transform)
test_dataloader = DataLoader(test_dataset,batch_size=20,shuffle=False)

images,labels = next(iter(test_dataloader))

with torch.no_grad():
    images = images.to(device)
    labels = labels.to(device)
    outputs = model(images)
    _,preds = torch.max(outputs,1)
    preds = preds.cpu()

# 创建画布和子图
fig, axes = plt.subplots(2, 5, figsize=(12, 3.5))
axes = axes.flatten()  # 将二维数组展平为一维

# 绘制每个子图
for i in range(len(test_dataset)):
    ax = axes[i]
    # 将图像从device转回CPU并去除通道维度
    ax.imshow(images[i].cpu().squeeze(), cmap="gray")
    # 设置标题显示真实标签和预测结果
    ax.set_title(f"label: {labels[i].item()}\npredict: {preds[i].item()}", fontsize=9)
    ax.axis('off')  # 隐藏坐标轴

plt.tight_layout()
plt.show()