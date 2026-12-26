import argparse, json, random
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, classification_report
from motionmind.data import VideoPathDataset
from motionmind.model import CNNLSTM

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def run_epoch(model, loader, criterion, device, optimizer=None):
    train = optimizer is not None
    model.train(train)
    losses, ys, ps = [], [], []
    for clips, labels in loader:
        clips, labels = clips.to(device), labels.to(device)
        if train: optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train):
            logits = model(clips); loss = criterion(logits, labels)
            if train:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        losses.append(loss.item())
        ys.extend(labels.cpu().tolist()); ps.extend(logits.argmax(1).cpu().tolist())
    return float(np.mean(losses)), accuracy_score(ys, ps), f1_score(ys, ps, average="macro", zero_division=0), ys, ps

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/splits.csv")
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--size", type=int, default=112)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    args=ap.parse_args()
    seed_everything(args.seed)
    df=pd.read_csv(args.csv)
    labels=sorted(df.class_name.unique()); mapping={name:i for i,name in enumerate(labels)}
    df["label"]=df.class_name.map(mapping)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out=Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out/"labels.json").write_text(json.dumps(labels, indent=2))
    loaders={}
    for split in ["train","val","test"]:
        part=df[df.split==split]
        ds=VideoPathDataset(part,args.frames,args.size)
        loaders[split]=DataLoader(ds,batch_size=args.batch_size,shuffle=(split=="train"),
                                  num_workers=2,pin_memory=torch.cuda.is_available())
    model=CNNLSTM(len(labels),pretrained=True).to(device)
    optimizer=torch.optim.AdamW(filter(lambda p:p.requires_grad,model.parameters()),lr=args.lr,weight_decay=1e-4)
    criterion=nn.CrossEntropyLoss()
    best=-1; history=[]
    for epoch in range(1,args.epochs+1):
        tr=run_epoch(model,loaders["train"],criterion,device,optimizer)
        va=run_epoch(model,loaders["val"],criterion,device)
        row={"epoch":epoch,"train_loss":tr[0],"train_acc":tr[1],"val_loss":va[0],"val_acc":va[1],"val_macro_f1":va[2]}
        history.append(row); print(row)
        if va[2]>best:
            best=va[2]
            torch.save({"state_dict":model.state_dict(),"num_classes":len(labels),
                        "labels":labels,"frames":args.frames,"size":args.size},out/"best_model.pt")
    pd.DataFrame(history).to_csv(out/"training_history.csv",index=False)
    ckpt=torch.load(out/"best_model.pt",map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    te=run_epoch(model,loaders["test"],criterion,device)
    report=classification_report(te[3],te[4],target_names=labels,output_dict=True,zero_division=0)
    (out/"test_report.json").write_text(json.dumps(report,indent=2))
    print(f"TEST accuracy={te[1]:.4f} macro_f1={te[2]:.4f}")
if __name__=="__main__": main()
