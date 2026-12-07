from torchvision import datasets, transforms
from torch.utils.data import DataLoader

def get_transform(img_size=224):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

def load_dataset(root, batch_size, num_workers=0):
    trans = get_transform()
    ds = datasets.ImageFolder(root=root, transform=trans)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2
    )
    return ds, loader

if __name__ == "__main__":
    ds, dl = load_dataset("data/bloodcell/train", batch_size=8)
    print(ds.class_to_idx)