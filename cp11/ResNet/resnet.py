import torch.nn as nn


class BasicBlock(nn.Module):

    expansion = 1

    def __init__(self,in_channel,out_channel,stride=1,downsample:nn.Sequential=None):
        super(BasicBlock,self).__init__()
        # 第一个卷积层
        self.conv1 = nn.Conv2d(in_channels=in_channel,out_channels=out_channel,kernel_size=3,stride=stride,padding=1,bias=False)
        self.bn1 = nn.BatchNorm2d(out_channel)
        self.relu = nn.ReLU(inplace=True)

        # 第二个卷积层
        self.conv2 = nn.Conv2d(in_channels=out_channel,out_channels=out_channel,kernel_size=3,stride=1,padding=1,bias=False)
        self.bn2 = nn.BatchNorm2d(out_channel)
        
        self.downsample = downsample

    def forward(self,x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        
        if self.downsample is not None:
            identity = self.downsample(x)
        
        out = identity+out
        out = self.relu(out)
        return out
        

class BottlenBlock(nn.Module):

    expansion = 4

    def __init__(self, in_channel,out_channel,stride=1,downsample:nn.Sequential=None):
        super(BottlenBlock,self).__init__()
        self.mid_channel = out_channel
        self.downsample = downsample

        
        self.conv1 = nn.Conv2d(in_channels=in_channel,out_channels=self.mid_channel,kernel_size=1,stride=1,bias=False)
        self.bn1 = nn.BatchNorm2d(self.mid_channel)

        self.conv2 = nn.Conv2d(in_channels=self.mid_channel,out_channels=self.mid_channel,kernel_size=3,stride=stride,padding=1,bias=False)
        self.bn2 = nn.BatchNorm2d(self.mid_channel)

        self.conv3 = nn.Conv2d(in_channels=self.mid_channel,out_channels=self.mid_channel*self.expansion,kernel_size=1,stride=1,bias=False)
        self.bn3= nn.BatchNorm2d(self.mid_channel*self.expansion)
        
        self.relu = nn.ReLU(inplace=True)

    def forward(self,x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)
        
        out = identity+out
        out = self.relu(out)






class ResNet(nn.Module):
    def __init__(self, block,layers,num_classes=1000):
        super(ResNet,self).__init__()
        self.in_channels = 64

        self.layer1 = nn.Sequential(
            nn.Conv2d(in_channels=3,out_channels=64,kernel_size=7,stride=2,padding=3,bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3,stride=2,padding=1)
        ) 

        self.layer2 = self._make_layer(block=block,out_channels=64,block_nums=layers[0])
        self.layer3 = self._make_layer(block=block,out_channels=128,block_nums=layers[1],stride=2)
        self.layer4 = self._make_layer(block=block,out_channels=256,block_nums=layers[2],stride=2)
        self.layer5 = self._make_layer(block=block,out_channels=512,block_nums=layers[3],stride=2)


        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1,1)),
            nn.Flatten(),
            nn.Linear(512*block.expansion,num_classes)
        )

    def _make_layer(self,block,out_channels,block_nums,stride=1):
        downsample = None
        # 情况1：不同的stage之间,用1x1的卷积stride=2来缩小维度并提升通道
        # 情况2：50/101/134同一个stage内第一个残差块中，BottlenBasic范式的残差块在最后一个卷积层会升通道
        #        所以在一第一个残差块内，用1x1的卷积stride=1来让x通道对齐F(X)在Residual内部,所以用in_channel和out_channel来判断
        if stride != 1 or self.in_channels != out_channels*block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(in_channels=self.in_channels,out_channels=out_channels*block.expansion,kernel_size=1,stride=stride),
                nn.BatchNorm2d(out_channels*block.expansion)
            )
        
        layers = [block(self.in_channels,out_channels,stride,downsample)]
        self.in_channels = out_channels*block.expansion
        # 因为每个stage的第一个ResidualBlock已经放到layers里了，所以只用放余下的block
        for _ in range(1,block_nums):
            layers.append(block(self.in_channels,out_channels))
        return nn.Sequential(*layers)
    
    def forward(self,x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        x = self.classifier(x)

        return x

def res_net18(num_classes=1000):
    return ResNet(BasicBlock,[2,2,2,2],num_classes)

def res_net50(num_classes=1000):
    return ResNet(BottlenBlock,[3,4,6,3],num_classes)