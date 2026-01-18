import os.path as osp
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torch.utils.tensorboard import SummaryWriter

class LeNet(nn.Module):
    def __init__(self):
        super(LeNet,self).__init__()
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

transform = transforms.Compose([
    transforms.Pad(2,fill=0),
    transforms.ToTensor(),
    transforms.Normalize((0.1307,),(0.3081,)) # mean≈0.1307, std≈0.3081
])

def evaluate(model,vaild_dataloader,device):
    model.eval()
    total = 0
    total_correct = 0
    total_loss = 0
    with torch.no_grad():
        for inputs,labels in vaild_dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = model(inputs)
            loss = Loss(outputs,labels)
            preds = torch.argmax(outputs,dim=1)
            correct = (preds==labels).sum().item()
            total_correct += correct
            total += labels.size(0)
            total_loss += loss.item()
    print(f"valid acc: {total_correct/total},valid loss: {total_loss/len(vaild_dataloader)}")
    return total_correct/total


DEVICE =torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 128 # 32 64 128
LR = 0.02 # 0.01 0.02
EPOCH = 10 # 10 15

train_dataset = datasets.MNIST(root='./data',train=True,download=True,transform=transform)
train_dataloader = DataLoader(train_dataset,batch_size=64,shuffle=True)
valid_dataset = datasets.MNIST(root='./data',train=False,download=True,transform=transform)
valid_dataloader = DataLoader(valid_dataset,batch_size=64,shuffle=False)

model = LeNet().to(DEVICE)
Loss = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(),lr=LR,momentum=0.9)
valid_acc = 0
model_path = r"/mnt/workspace/rethinkFun/cp11/output"

writer = SummaryWriter(osp.join(model_path,r"runs/mnist_experiment"))
# tensorboard --logdir=/mnt/workspace/output/runs

for epoch in range(EPOCH):
    running_loss = 0.0
    step = 0
    for inputs,labels in train_dataloader:
        inputs = inputs.to(DEVICE)
        labels = labels.to(DEVICE)
        outputs = model(inputs)
        loss = Loss(outputs,labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        step += 1

        if step % 100 == 0:
            writer.add_scalar("Loss/train",loss.item(),epoch * len(train_dataloader) + step)
            print(f"train epoch: {epoch+1}, step: {step}, batch_loss: {running_loss/100:.4f}")
            running_loss = 0.0
    acc = evaluate(model,valid_dataloader,DEVICE)
    if acc > valid_acc:
        torch.save(model.state_dict(),osp.join(model_path,r"best_model.pth"))
        valid_acc = acc
writer.close()