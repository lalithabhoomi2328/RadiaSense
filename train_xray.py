import argparse, os, json
import numpy as np, pandas as pd, torch, torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.metrics import roc_auc_score

LABELS=["Atelectasis","Cardiomegaly","Effusion","Infiltration","Mass","Nodule",
        "Pneumonia","Pneumothorax","Consolidation","Edema","Emphysema",
        "Fibrosis","Pleural_Thickening","Hernia"]

class NIHImages(Dataset):
    def __init__(self,frame,image_dir,train=False):
        self.df=frame.reset_index(drop=True); self.image_dir=image_dir
        ops=[transforms.Resize((224,224))]
        if train: ops.append(transforms.RandomHorizontalFlip())
        ops += [transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])]
        self.tf=transforms.Compose(ops)
    def __len__(self): return len(self.df)
    def __getitem__(self,i):
        r=self.df.iloc[i]
        img=Image.open(os.path.join(self.image_dir,r["Image Index"])).convert("RGB")
        findings=set(str(r["Finding Labels"]).split("|"))
        y=torch.tensor([float(k in findings) for k in LABELS])
        return self.tf(img),y

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data_dir",default="data/chest_xray"); p.add_argument("--epochs",type=int,default=3)
    p.add_argument("--batch_size",type=int,default=16); a=p.parse_args()
    csv=os.path.join(a.data_dir,"Data_Entry_2017.csv"); imgdir=os.path.join(a.data_dir,"images")
    if not os.path.isfile(csv) or not os.path.isdir(imgdir):
        raise FileNotFoundError("Add NIH Data_Entry_2017.csv and extracted images under data/chest_xray.")
    os.makedirs("outputs",exist_ok=True); os.makedirs("models",exist_ok=True)
    df=pd.read_csv(csv).sample(min(10000,len(pd.read_csv(csv))),random_state=42).reset_index(drop=True)
    cut=int(.8*len(df)); tr=NIHImages(df.iloc[:cut],imgdir,True); va=NIHImages(df.iloc[cut:],imgdir)
    tl=DataLoader(tr,batch_size=a.batch_size,shuffle=True,num_workers=2); vl=DataLoader(va,batch_size=a.batch_size)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=models.resnet18(weights=models.ResNet18_Weights.DEFAULT); model.fc=nn.Linear(model.fc.in_features,14); model.to(device)
    opt=torch.optim.Adam(model.parameters(),lr=1e-4); loss_fn=nn.BCEWithLogitsLoss()
    for ep in range(a.epochs):
        model.train(); total=0
        for x,y in tl:
            x,y=x.to(device),y.to(device); opt.zero_grad(); loss=loss_fn(model(x),y); loss.backward(); opt.step(); total+=loss.item()
        print(f"Epoch {ep+1}/{a.epochs} loss={total/max(1,len(tl)):.4f}")
    model.eval(); ys=[]; ps=[]
    with torch.no_grad():
        for x,y in vl: ps.extend(torch.sigmoid(model(x.to(device))).cpu().numpy()); ys.extend(y.numpy())
    ys=np.asarray(ys); ps=np.asarray(ps); auc={}
    for i,label in enumerate(LABELS):
        try: auc[label]=float(roc_auc_score(ys[:,i],ps[:,i]))
        except ValueError: auc[label]=None
    torch.save({"state_dict":model.state_dict(),"labels":LABELS},"models/chest_xray_resnet18.pth")
    with open("outputs/xray_auc.json","w") as f: json.dump(auc,f,indent=2)
    print("Saved NIH Chest X-ray model and AUC metrics.")
if __name__=="__main__": main()
