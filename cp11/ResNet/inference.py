import os 
import os.path as osp
import torch
import torch.nn as nn
from torch.utils.data import DataLoader,Dataset
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
from resnet import BasicBlock,BottlenBlock,ResNet
from torchvision import models


def list_image_file(root_dir):
    images_abspath = []
    for dirpath, _, filenames in os.walk(root_dir):
        for fn in filenames:
            if fn.lower().endswith((".jpg",".jpeg",".png")):
                try:
                    abspath = os.path.join(dirpath, fn)
                    with Image.open(abspath) as img:
                        img.verify()
                    images_abspath.append(abspath)
                except Exception:
                    print(f"Warning: Skipping corrupted image {fn}")
    return images_abspath


def verify(dir_path,label_exists = False):
    if label_exists == True:
        classes = ["Cat","Dog"]
        label = {"Cat":0,"Dog":1}
        all_samples = []
        for cls in classes:
            cls_dir = osp.join(dir_path,cls)
            for fname in os.listdir(cls_dir):
                if not fname.lower().endswith((".jpg",".jpeg",".png")):
                    continue
                file_path = osp.join(cls_dir,fname)
                try:
                    with Image.open(file_path) as img:
                        img.verify()
                    all_samples.append((file_path,label[cls]))
                except Exception:
                    print(f"Warning: Skipping corrupted image {file_path}")
        return all_samples
    else:
        all_samples = list_image_file(dir_path)
        return all_samples



class ImageDataset(Dataset):
    def __init__(self,samples,transform,label_exist=True):
        self.samples = samples
        self.transform = transform
        self.label_exist = label_exist
    
    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        if self.label_exist:
            sample,label = self.samples[index]
            with Image.open(sample) as img:
                img.convert("RGB")
                if self.transform:
                    img = self.transform(img)
            return img,int(label)
        else:
            sample = self.samples[index]
            with Image.open(sample) as img:
                img.convert("RGB")
                if self.transform:
                    img = self.transform(img)
            return img,sample

IMAGE_SIZE = 128
BATCH_SIZE = 64
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE,IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

train_verision = "v3"

project_path = r"/root/autodl-tmp/rethinkFun/cp11/ResNet"
dir_path = osp.join(project_path,r"test")
model_path = osp.join(project_path,f"output/best_model_{train_verision}.pth")

data_samples = verify(dir_path)
test_dataset = ImageDataset(data_samples,transform=transform,label_exist=False)
test_dataloader = DataLoader(test_dataset,batch_size=1,shuffle=False)

# model = ResNet(BasicBlock,[2,2,2,2],num_classes=1).to(device=DEVICE)

# model = models.resnet18(pretrained = True)
# for param in model.parameters():
#     param.requires_grad = False
# in_features = model.fc.in_features
# model.fc = nn.Linear(in_features,1)
# model.to(DEVICE)

model = models.resnet18(pretrained = True)
for param in model.parameters():
    param.requires_grad=False
for param in model.layer4.parameters():
    param.requires_grad=True

in_features = model.fc.in_features
model.fc = nn.Linear(in_features,1)
model = model.to(DEVICE)

state = torch.load(model_path)
check = model.load_state_dict(state)
print(check)
model.eval()
label = {0:"Cat",1:"Dog"}


prediction_dir = f"/root/autodl-tmp/rethinkFun/cp11/ResNet/prediction/prediction_{train_verision}"
os.makedirs(prediction_dir,exist_ok=True)

with torch.no_grad():
    idx = 0 
    for image,abspath in test_dataloader:
        image = image.to(DEVICE)
        abspath = abspath[0]
        preds = (model(image) >0)
        preds = preds.int().item()
        print(f"img:{abspath}\npredict:{label[preds]}")
        with Image.open(abspath) as img:
            save_path = f"/root/autodl-tmp/rethinkFun/cp11/ResNet/prediction/prediction_{train_verision}/result_{idx}_{label[preds]}.jpg"
            img.save(save_path)  # 直接保存原图
            print(f"图片已保存: {save_path}")
        idx += 1


        # with Image.open(abspath) as img:

        #     plt.imshow(img)
        #     plt.title(label[preds])
        #     plt.axis("off")
        #     plt.show(block=False)

        #     plt.waitforbuttonpress()  # 鼠标/键盘任意操作继续
        #     plt.close()

    