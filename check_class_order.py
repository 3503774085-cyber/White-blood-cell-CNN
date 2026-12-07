from torchvision.datasets import ImageFolder

train_ds = ImageFolder("data/bloodcell/train")
test_ds  = ImageFolder("data/bloodcell/test")
simple_ds= ImageFolder("data/bloodcell/simple_test")

print("TRAIN: ", train_ds.class_to_idx)
print("TEST:  ", test_ds.class_to_idx)
print("SIMPLE:", simple_ds.class_to_idx)
