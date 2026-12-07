import yaml
import torch
from torchvision import transforms
from PIL import Image
from model import get_resnet18
import sys

def predict_image(img_path, cfg_path, weight_path):

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running prediction on: {device}")


    trans = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


    model = get_resnet18(num_classes=4).to(device)
    model.load_state_dict(torch.load(weight_path, map_location=device))
    model.eval()


    img = Image.open(img_path).convert("RGB")
    tensor_img = trans(img).unsqueeze(0)
    tensor_img = tensor_img.to(device)


    with torch.no_grad():
        output = model(tensor_img)
        prob = torch.softmax(output, dim=1)
        pred_idx = torch.argmax(prob, dim=1).item()


    class_names = ["EOSINOPHIL", "LYMPHOCYTE", "MONOCYTE", "NEUTROPHIL"]
    pred_class = class_names[pred_idx]
    confidence = prob[0][pred_idx].item() * 100


    print("\n===== Single Image Prediction =====")
    print(f"Image path: {img_path}")
    print(f"Predicted cell type: {pred_class}")
    print(f"Confidence: {confidence:.2f} %")


    print("\n[Demo Hint (FOR ASSIGNMENT ONLY, NOT CLINICAL DIAGNOSIS)]")
    if pred_class == "LYMPHOCYTE":
        print("→ Predicted: Lymphocyte. High abundance may relate to viral infection in demo scenario.")
    elif pred_class == "EOSINOPHIL":
        print("→ Predicted: Eosinophil. Elevated count often associated with allergic reactions (demo).")
    elif pred_class == "MONOCYTE":
        print("→ Predicted: Monocyte. Plays a role in fighting chronic infection (demo).")
    else:
        print("→ Predicted: Neutrophil. Primary cell for bacterial infection response (demo).")


    result_text = (
        f"===== Single Image Prediction =====\n"
        f"Image path: {img_path}\n"
        f"Predicted cell type: {pred_class}\n"
        f"Confidence: {confidence:.2f} %\n"
    )
    with open("outputs/single_predict_log.txt", "w", encoding="utf-8") as f:
        f.write(result_text)
    print("\n Result saved to outputs/single_predict_log.txt")


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Usage:")
        print(r'python predict_single.py configs/config.yaml outputs/best_model.pt "C:\Users\29679\Pictures\test_blood.jpg"')
        sys.exit()
    cfg = sys.argv[1]
    weight = sys.argv[2]
    picture = sys.argv[3]
    predict_image(picture, cfg, weight)
