import yaml
import torch
from torchvision import transforms
from PIL import Image
import os
import sys

def predict_batch_unlabelled(folder_path, cfg_path, weight_path):

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Running on: {device}", flush=True)


    trans = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


    from model import get_resnet18
    model = get_resnet18(num_classes=4).to(device)
    model.load_state_dict(torch.load(weight_path, map_location=device))
    model.eval()
    print("[INFO] Model loaded successfully", flush=True)

    class_names = ["EOSINOPHIL", "LYMPHOCYTE", "MONOCYTE", "NEUTROPHIL"]
    count_dict = {k: 0 for k in class_names}
    total_img = 0


    for fname in os.listdir(folder_path):
        if fname.lower().endswith((".jpg", ".jpeg", ".png")):
            img_full = os.path.join(folder_path, fname)
            try:
                img = Image.open(img_full).convert("RGB")
                tensor_img = trans(img).unsqueeze(0)
                tensor_img = tensor_img.to(device)

                with torch.no_grad():
                    out = model(tensor_img)
                    prob = torch.softmax(out, dim=1)
                    pred_idx = torch.argmax(prob, dim=1).item()

                pred_cls = class_names[pred_idx]
                count_dict[pred_cls] += 1
                total_img += 1
                print(f"[SCAN] {fname} → Pred: {pred_cls}", flush=True)
            except Exception as e:
                print(f"[SKIP] {fname}, error: {str(e)}", flush=True)


    result = "\n===== Batch Unlabelled Prediction Report =====\n"
    result += f"Total scanned images: {total_img}\n\n"
    for cell, num in count_dict.items():
        pct = (num / total_img) * 100 if total_img > 0 else 0
        line = f"{cell}: {num}  |  {pct:.2f} %\n"
        result += line

    result += "\n[Demo Hint (FOR ASSIGNMENT ONLY, NOT CLINICAL DIAGNOSIS)]\n"
    result += "Estimated white blood cell proportion from unlabelled blood smear images.\n"

    print(result, flush=True)


    out_log = os.path.join("outputs", "predict_batch_unlabelled.txt")
    with open(out_log, "w", encoding="utf-8") as f:
        f.write(result)
    print(f"\n Report saved to: {out_log}", flush=True)


if __name__ == "__main__":
    try:
        if len(sys.argv) < 4:
            print("Usage:", flush=True)
            print(r'python -u predict_batch.py configs/config.yaml outputs/best_model.pt "data/bloodcell/simple-test"', flush=True)
            sys.exit()
        cfg = sys.argv[1]
        weight = sys.argv[2]
        folder = sys.argv[3]
        predict_batch_unlabelled(folder, cfg, weight)
    except Exception as e:
        print("\n ERROR:", flush=True)
        import traceback
        traceback.print_exc()