import os
import os.path as osp
from tqdm import tqdm
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset,DataLoader
from torchvision import transforms
import random
from torch.utils.tensorboard import SummaryWriter
from resnet import BasicBlock,BottlenBlock,ResNet
from torchvision import models

# 读取数据
def verify(dir_path):
    classes = ["Cat","Dog"]
    label = {classes[0]:0,classes[1]:1}
    all_samples = []
    for cls in classes:
        cls_dir = osp.join(dir_path,cls)
        for fname in tqdm(os.listdir(cls_dir)):
            if not fname.lower().endswith((".jpg",".jpeg",".png")):
                continue

            file_path = osp.join(cls_dir,fname)
            try:
                with Image.open(file_path) as img:
                    img.verify()
                all_samples.append((file_path,label[cls]))
            except Exception as e:
                print(f"Warning: Skipping corrupted image {file_path}")
    return all_samples

# Dataset
class ImageDataset(Dataset):
    def __init__(self,samples,transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, index):
        img,label = self.samples[index]
        with Image.open(img) as img:
            img = img.convert("RGB")
            if self.transform:
                img = self.transform(img)
        return img,label
    
# evaluate
def evaluate(model,vaild_dataloader,device):
    model.eval()
    total = 0
    total_correct = 0
    total_loss = 0
    with torch.no_grad():# with就是一个自动闭合器，evaluate时候把梯度计算关了，evaluate结束再把这个状态取消了
        for images,labels in vaild_dataloader:        
            images = images.to(device) 
            labels = labels.unsqueeze(1).float().to(device)

            outputs = model(images)
            loss = criterion(outputs,labels)
            preds = (outputs>0).float()
            correct = (preds==labels).sum().item()
            total_loss += loss.item()
            total_correct += correct
            total += labels.size(0)
    return total_correct/total,total_loss/len(vaild_dataloader)

# train
BATCH_SIZE = 128
LR = 2e-4
WEIGHT_DECAY = 3e-5
IMAGE_SIZE = 128
EPOCH = 15
PRINT_STEP = 100
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
writer = SummaryWriter(r"/root/autodl-tmp/rethinkFun/cp11/ResNet/output/runs/CnD_experiment")


dir_path = r"/root/autodl-tmp/dataSet/PetImages"
all_samples = verify(dir_path)
random.seed(42)
random.shuffle(all_samples)
train_size = int(len(all_samples)*0.8)
train_data = all_samples[:train_size]
vaild_data = all_samples[train_size:]


train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE,IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

])

valid_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE,IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

])

train_dataset = ImageDataset(train_data,train_transform)
train_dataloader = DataLoader(train_dataset,batch_size=BATCH_SIZE,shuffle=True,num_workers=4)
vaild_dataset = ImageDataset(vaild_data,valid_transform)
vaild_dataloader = DataLoader(vaild_dataset,batch_size=BATCH_SIZE,num_workers=4)

# 从0开始训练:v1
# train_version = "v1"
# model = ResNet(BasicBlock,[2,2,2,2],num_classes=1).to(DEVICE)   

# 迁移学习：只冻结分类头:v2
# train_version = "v2"
# model = models.resnet18(pretrained = True)
# for param in model.parameters():
#     param.requires_grad = False

# in_features = model.fc.in_features
# model.fc = nn.Linear(in_features,1) # 生成新的2分类头，这怎么操作的内部
# model = model.to(DEVICE) # 模型转到gpu上的操作要放到新分类头之后，否则会出现设备不一的问题

# # 迁移学习：解冻分类头和部分backbone:v3
train_version = "v3"
model = models.resnet18(pretrained = True).to(DEVICE) 
for param in model.parameters():
    param.requires_grad = False
for param in model.layer4.parameters():
    param.requires_grad = True
in_features = model.fc.in_features
model.fc = nn.Linear(in_features,1)
model = model.to(DEVICE)

criterion = nn.BCEWithLogitsLoss() #在损失函数内部把 sigmoid + BCE 合在一起，稳定很多,不要在输出层用nn.sigmoid
optimizer = torch.optim.Adam(model.parameters(),lr=LR)
best_acc = 0

for epoch in range(EPOCH):
    model.train()
    step = 0
    running_loss = 0.0
    total_correct = 0
    for imgs,labels in train_dataloader:
        imgs = imgs.to(DEVICE)
        labels = labels.unsqueeze(1).float().to(DEVICE)

        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs,labels)
        loss.backward()
        optimizer.step()

        correct = ((outputs>0)==labels).sum().item()
        total_correct+= correct

        running_loss += loss.item()
        step+=1

        if step % PRINT_STEP == 0:
            writer.add_scalar("train/Loss",loss.item(),epoch*len(train_dataloader)+step)
            print(f"epoch:{epoch+1},step:{step},avgloss:{running_loss/PRINT_STEP:.4f}")
            running_loss = 0.0
    vaild_acc,valid_loss = evaluate(model,vaild_dataloader,DEVICE)
    print(f"epoch:{epoch+1}/{EPOCH}: train acc:{total_correct/len(train_dataset):.4f}")
    print(f"epoch:{epoch+1}/{EPOCH}: valid_loss:{valid_loss},validation acc:{vaild_acc:.4f}")
    if vaild_acc > best_acc:
        torch.save(model.state_dict(),f"/root/autodl-tmp/rethinkFun/cp11/ResNet/output/best_model_{train_version}.pth")
        best_acc = vaild_acc
writer.close()
print("Train complete: writer.close()")