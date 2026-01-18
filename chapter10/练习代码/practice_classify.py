from PIL import Image
import os
import os.path as osp
import torch
from torch.utils.data import Dataset,DataLoader
import torch.nn as nn
import random
from torchvision import transforms
from tqdm import tqdm


def verify_image(image_folder):
    classes = ["Cat","Dog"]
    class_to_idx = {classes[0]:0,classes[1]:1}
    samples = []
    for class_name in classes:
        cls_dir = osp.join(image_folder,class_name)
        for fname in tqdm(os.listdir(cls_dir)):
            if not fname.lower().endswith((".jpg",".jpeg",".png")):
                continue
            path = osp.join(cls_dir,fname)
            try:
                with Image.open(path) as img:
                    img.verify()
                samples.append((path,class_to_idx[class_name]))
            except Exception as e:
                print(e)
                print(f"Warning: Skipping corrupted image {path}")
    return samples

class ImageDataset(Dataset):
    def __init__(self,samples,transform=None): # 何意味
        self.samples = samples
        self.transform = transform
    
    def __getitem__(self, index):
        path,label = self.samples[index][0],self.samples[index][1]
        with Image.open(path) as img:
            img = img.convert("RGB")
            if self.transform:
                img = self.transform(img)
        return img,label
    
    def __len__(self):
        return len(self.samples)

class CNNmodel(nn.Module):
    def __init__(self,):
        super().__init__()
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
            nn.Sigmoid()
        )
    
    def forward(self,inputs):
        return self.model(inputs)
    
def evaluate(model,test_dataloader,device):
    model.eval()
    total = 0
    total_correct = 0

    with torch.no_grad():
        for inputs,labels in test_dataloader:
            inputs = inputs.to(device)
            labels = labels.unsqueeze(1).to(device)
            
            outputs = model(inputs)
            preds = (outputs>0.5).float()
            correct = (preds==labels).sum().item()
            total_correct += correct
            total += labels.size(0)

    acc = total_correct/total
    return acc

if __name__ == "__main__":

    DATA_DIR = r"D:\Course\rethinkFun\chapter9.卷积神经网络\archive\PetImages"                       
    BATCH_SIZE = 64
    IMG_SIZE = 128
    EPOCH = 10
    LR = 0.01
    PRINT_STEP = 100

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    all_samples = verify_image(DATA_DIR)
    random.seed(42)
    random.shuffle(all_samples)
    train_size = int(len(all_samples)*0.8) # 注意结果要转换
    train_samples = all_samples[:train_size]
    vaild_samples = all_samples[train_size:]

    data_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE,IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    train_dataset = ImageDataset(train_samples,data_transform)
    train_dataloader = DataLoader(train_dataset,batch_size=BATCH_SIZE,shuffle=True,num_workers=4)
    vaild_dataset = ImageDataset(vaild_samples,data_transform)
    vaild_dataloader = DataLoader(vaild_dataset,batch_size=BATCH_SIZE,shuffle=False,num_workers=4)


    model = CNNmodel().to(DEVICE)
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(),lr=LR)


    model.train()

    for epoch in range(EPOCH):
        running_loss = 0
        step = 0
        for inputs,labels in train_dataloader:
            step += 1
            inputs = inputs.to(DEVICE)
            labels = labels.float().unsqueeze(1).to(DEVICE) 
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs,labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            if (step+1) % PRINT_STEP == 0:
                avg_loss = running_loss / PRINT_STEP
                print(f"  Step [{step + 1}] - Loss: {avg_loss:.4f}")
                running_loss = 0.0

        val_acc = evaluate(model,vaild_dataloader,DEVICE)
        print(f"Vaildation Accuracy after epoch {epoch+1}: {val_acc}")