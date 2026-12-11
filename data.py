from pathlib import Path
import os
from torchvision import transforms
from torch.utils.data import DataLoader
from PIL import Image
import torch


def get_dataloaders():
    batch_size=1
    num_workers=0
    transformer = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    def load_one(path):
        return transformer(Image.open(path).convert("RGB"))


    trainA_path = Path("grumpifycat/trainA")
    trainB_path = Path("grumpifycat/trainB")

    paths_A = []
    paths_B = []

    for file in os.scandir(trainA_path):
        if file.is_file():
            paths_A.append(Path(file.path))

    for file in os.scandir(trainB_path):
        if file.is_file():
            paths_B.append(Path(file.path))



    EXTS = {".jpg", ".jpeg", ".png", ".webp"}

    dataA = DataLoader(
        paths_A,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=lambda batch: torch.stack([load_one(p) for p in batch])
    )

    dataB = DataLoader(
        paths_B,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=lambda batch: torch.stack([load_one(p) for p in batch])
    )

    return dataA, dataB






