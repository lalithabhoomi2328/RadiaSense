import argparse, os, json
import torch, torch.nn as nn
from torch.optim import Adam
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from src.models import build_model
from src.data_utils import make_mri_loaders

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data_dir",default="data/brain_mri")
    p.add_argument("--model",default="cnn",choices=["cnn","resnet18","vgg16","vit_b_16"])
    p.add_argument("--epochs",type=int,default=5)
    p.add_argument("--batch_size",type=int,default=16)
    p.add_argument("--lr",type=float,default=1e-4)
    a=p.parse_args()
    os.makedirs("models",exist_ok=True); os.makedirs("outputs",exist_ok=True)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_set,test_set,train_dl,test_dl=make_mri_loaders(a.data_dir,a.batch_size)
    model=build_model(a.model,len(train_set.classes),pretrained=(a.model!="cnn")).to(device)
    loss_fn=nn.CrossEntropyLoss(); opt=Adam(model.parameters(),lr=a.lr)
    history=[]
    for ep in range(a.epochs):
        model.train(); total_loss=0; correct=0; total=0
        for x,y in train_dl:
            x,y=x.to(device),y.to(device); opt.zero_grad()
            out=model(x); loss=loss_fn(out,y); loss.backward(); opt.step()
            total_loss+=loss.item(); correct+=(out.argmax(1)==y).sum().item(); total+=len(y)
        row={"epoch":ep+1,"loss":total_loss/max(1,len(train_dl)),"train_accuracy":correct/max(1,total)}
        history.append(row)
        print(f"Epoch {ep+1}/{a.epochs} | loss={row['loss']:.4f} | train accuracy={row['train_accuracy']*100:.2f}%")
    model.eval(); truth=[]; pred=[]
    with torch.no_grad():
        for x,y in test_dl:
            pred.extend(model(x.to(device)).argmax(1).cpu().tolist()); truth.extend(y.tolist())
    acc=accuracy_score(truth,pred)
    print(f"Test accuracy: {acc*100:.2f}%")
    print(classification_report(truth,pred,target_names=test_set.classes,zero_division=0))
    torch.save({"state_dict":model.state_dict(),"classes":train_set.classes,"architecture":a.model},f"models/mri_{a.model}.pth")
    with open("outputs/mri_metrics.json","w") as f: json.dump({"test_accuracy":acc,"history":history,"classes":train_set.classes},f,indent=2)
    cm=confusion_matrix(truth,pred)
    plt.figure(figsize=(7,6)); sns.heatmap(cm,annot=True,fmt="d",xticklabels=test_set.classes,yticklabels=test_set.classes,cmap="Blues")
    plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title("MRI Confusion Matrix")
    plt.tight_layout(); plt.savefig("outputs/mri_confusion_matrix.png",dpi=160)
    print("Saved model and evaluation outputs.")

if __name__=="__main__": main()
