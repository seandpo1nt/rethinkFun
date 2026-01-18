import torch
import torch.nn as nn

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

bad_path = r"D:\Course\rethinkFun\chapter10\output\best_model_v3.pth"
good_path = r"D:\Course\rethinkFun\chapter10\output\recovered_state_dict_v3.pth"

obj = torch.load(bad_path, map_location="cpu")

if isinstance(obj, dict):
    state = obj                      # 本来就是 state_dict
elif callable(obj):
    state = obj()                    # 你这种：保存了 model.state_dict（绑定方法）
else:
    state = obj.state_dict()         # 如果你保存过整个 model

torch.save(state, good_path)
print("saved:", good_path)