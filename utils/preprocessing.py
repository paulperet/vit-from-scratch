from models.utilities.patchify import image_to_patches_sequential
from utils.transforms import transform
from datasets import load_dataset
import torch

def preprocess(data):
    images = torch.stack([image_to_patches_sequential(image, res_patch=16) for image in data["image"]])
    print(images.shape)
    labels = torch.tensor(data["label"])

    return images, labels

if __name__ == "__main__":
    "Test on a small subset of ImageNet"
    subset = load_dataset("benjamin-paine/imagenet-1k-256x256", split="test").with_transform(transform)
    processed = preprocess(subset[:32])
    print(processed[0].shape, processed[1].shape)