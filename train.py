import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from dataset import load_dataset
from model import get_resnet18
from tqdm import tqdm
import sys
import matplotlib.pyplot as plt

def main(cfg_path):
    torch.backends.cudnn.benchmark = True
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_root = cfg["data"]["train_root"]
    batch_size = cfg["data"]["batch_size"]
    nw = cfg["data"]["num_workers"]
    epochs = cfg["train"]["epochs"]
    lr = cfg["train"]["lr"]
    wd = cfg["train"]["weight_decay"]
    save_file = cfg["train"]["save_path"]

    train_ds, train_loader = load_dataset(train_root, batch_size, nw)
    print("Train class map:", train_ds.class_to_idx)

    model = get_resnet18(num_classes=4).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=wd)

    best_acc = 0.0

    loss_history = []
    acc_history = []

    for epoch in range(1, epochs+1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        batch_num = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:2d}/{epochs}")
        for imgs, labels in pbar:
            imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            pred = torch.argmax(out, dim=1)
            correct += (pred == labels).sum().item()
            total += labels.size(0)
            batch_num += 1

            train_loss = running_loss / batch_num
            train_acc = correct / total
            pbar.set_postfix(loss=f"{train_loss:.4f}", acc=f"{train_acc:.4f}")


        loss_history.append(train_loss)
        acc_history.append(train_acc)

        if train_acc > best_acc:
            best_acc = train_acc
            torch.save(model.state_dict(), save_file)
            print(f"\n✅ Saved best model, acc={best_acc:.4f}")

    print("\nTraining finished! Best acc:", best_acc)


    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(loss_history, color="#222")
    ax1.set_title("Training Loss")
    ax1.set_xlabel("Epoch")
    ax2.plot(acc_history, color="#222")
    ax2.set_title("Training Accuracy")
    ax2.set_xlabel("Epoch")
    plt.tight_layout()
    plt.savefig("outputs/training_curve.png", dpi=300)
    plt.close()
    print("📈 Training curve saved: outputs/training_curve.png")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python train.py configs/config.yaml")
        sys.exit()
    main(sys.argv[1])