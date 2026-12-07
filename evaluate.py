import yaml
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from model import get_resnet18
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np
import sys

def main(cfg_path, weight_path):
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluate on: {device}")

    test_root = cfg["data"]["test_root"]
    batch_size = cfg["data"]["batch_size"]
    nw = cfg["data"]["num_workers"]

    trans = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    test_ds = datasets.ImageFolder(test_root, transform=trans)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=nw, pin_memory=True)
    class_names = list(test_ds.class_to_idx.keys())

    model = get_resnet18(num_classes=4).to(device)
    model.load_state_dict(torch.load(weight_path, map_location=device))
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        pbar = tqdm(test_loader, desc="Evaluating")
        for imgs, labels in pbar:
            imgs = imgs.to(device)
            out = model(imgs)
            pred = torch.argmax(out, dim=1)
            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())


    report = classification_report(all_labels, all_preds, target_names=class_names)
    cm = confusion_matrix(all_labels, all_preds)


    print("\n===== Evaluation Result =====")
    print(report)
    print("Confusion Matrix:")
    print(cm)


    with open("outputs/result_log.txt","w",encoding="utf-8") as logf:
        logf.write("===== Evaluation Result =====\n")
        logf.write(report)
        logf.write("\nConfusion Matrix:\n")
        logf.write(str(cm))
    print("✅ Log saved to outputs/result_log.txt")


    plt.figure(figsize=(6,6))
    plt.imshow(cm, cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xticks(np.arange(len(class_names)), class_names, rotation=45)
    plt.yticks(np.arange(len(class_names)), class_names)
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            plt.text(j,i,str(cm[i][j]),ha="center",va="center")
    plt.tight_layout()
    plt.savefig("outputs/confusion_matrix.png",dpi=300)
    plt.close()
    print(" Confusion matrix saved: outputs/confusion_matrix.png")

if __name__ == "__main__":
    if len(sys.argv) <3:
        print("Usage: python evaluate.py configs/config.yaml outputs/best_model.pt")
        sys.exit()
    main(sys.argv[1], sys.argv[2])
