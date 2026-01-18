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


# 读取数据
def verify(dir_path):
    classes = ["Cat","Dog"]
    label = {classes[0]:0,classes[1]:1}
    all_samples = []
    for cls in classes:
        img_dir_path = osp.join(dir_path,cls)
        for fname in tqdm(os.listdir(img_dir_path)):
            if not fname.lower().endswith((".jpg",".jpeg",".png")):
                continue

            file_path = osp.join(img_dir_path,fname)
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

# model
class CNNmodel(nn.Module):
    def __init__(self):
        super(CNNmodel,self).__init__()
        self.model = nn.Sequential(
            nn.Conv2d(in_channels=3,out_channels=16,kernel_size=3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2,stride=2),
            
            nn.Conv2d(in_channels=16,out_channels=32,kernel_size=3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2,stride=2),

            nn.Conv2d(in_channels=32,out_channels=64,kernel_size=3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2,stride=2),

            nn.Conv2d(in_channels=64,out_channels=128,kernel_size=3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2,stride=2),

            nn.Conv2d(in_channels=128,out_channels=1,kernel_size=1),
            nn.AdaptiveAvgPool2d((1,1)),
            nn.Flatten(),
            nn.Linear(1,1),
        )
    
    def forward(self,x): # 这里的x就是特征输入，不用inputs表示，inputs既能表示样本量还能表示输入的张量
        return self.model(x)
    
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

            avg_acc = total_correct/total
            avg_loss = total_loss/len(vaild_dataloader)
    return avg_acc,avg_loss

# train
BATCH_SIZE = 64
LR = 1e-3
WEIGHT_DECAY = 0
IMAGE_SIZE = 128
EPOCH = 25
PRINT_STEP = 100
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_path = r"/mnt/workspace/rethinkFun/cp10/output"
writer = SummaryWriter(osp.join(model_path,r"runs/mnist_experiment"))


dir_path = "/mnt/data/catsdogs/PetImages"
all_samples = verify(dir_path)
random.seed(42)
random.shuffle(all_samples)
train_size = int(len(all_samples)*0.8)
train_data = all_samples[:train_size]
vaild_data = all_samples[train_size:]


train_transform = transforms.Compose([
    # transforms.RandomResizedCrop((IMAGE_SIZE,IMAGE_SIZE), scale=(0.9, 1.0), ratio=(0.75, 1.33)),    
    # transforms.RandomHorizontalFlip(p=0.5),
    # transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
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

model = CNNmodel().to(DEVICE)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(),lr=LR,weight_decay=WEIGHT_DECAY)
best_acc = 0

for epoch in range(EPOCH):
    model.train()
    step = 0
    running_loss = 0.0
    correct = 0
    for imgs,labels in train_dataloader:
        imgs = imgs.to(DEVICE)
        labels = labels.unsqueeze(1).float().to(DEVICE)

        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs,labels)
        preds = (outputs>0).float()
        correct += (preds==labels).sum().item()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        step+=1

        if step % PRINT_STEP == 0:
            writer.add_scalar("train/Loss",loss.item(),epoch*len(train_dataloader)+step)
            print(f"epoch:{epoch+1},step:{step},avgloss:{running_loss/PRINT_STEP:.4f}")
            running_loss = 0.0
    
    valid_acc,valid_loss = evaluate(model,vaild_dataloader,DEVICE)
    print(f"epoch:{epoch+1}/{EPOCH}: train acc:{correct/len(train_dataset):.4f}")
    print(f"epoch:{epoch+1}/{EPOCH}: validation acc:{valid_acc:.4f},validation loss:{valid_loss:.4f}")
    if valid_acc > best_acc:
        torch.save(model.state_dict(),osp.join(model_path,r"best_model_v3.pth"))
        best_acc = valid_acc

writer.close()
print("Train complete: writer.close()")