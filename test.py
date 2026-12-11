from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torchvision import transforms
from models import Generator


def save_side_by_side(x_tensor, y_tensor, out_path):
    x_img = (
        (x_tensor.squeeze(0).cpu().permute(1, 2, 0) * 0.5 + 0.5)
        .clamp(0, 1)
        .numpy()
        * 255
    ).astype(np.uint8)
    y_img = (
        (y_tensor.squeeze(0).cpu().permute(1, 2, 0) * 0.5 + 0.5)
        .clamp(0, 1)
        .numpy()
        * 255
    ).astype(np.uint8)
    combined = np.concatenate([x_img, y_img], axis=1)
    Image.fromarray(combined).save(out_path)


def run_inference(
    ckpt_path="models/cyclegan_epoch_310.pth",
    input_dir="grumpifycat/trainA",
    out_dir="results_epoch_310",
    limit=10,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_path_dir = Path(out_dir)
    out_path_dir.mkdir(parents=True, exist_ok=True)

    Gen_Y = Generator(256).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    state_dict = ckpt["Gen_Y"] if isinstance(ckpt, dict) and "Gen_Y" in ckpt else ckpt
    Gen_Y.load_state_dict(state_dict)
    Gen_Y.eval()

    tfm = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    exts = {".jpg", ".jpeg", ".png", ".webp"}
    img_paths = sorted(
        p for p in Path(input_dir).iterdir() if p.is_file() and p.suffix.lower() in exts
    )
    if limit is not None:
        img_paths = img_paths[:limit]

    with torch.no_grad():
        for idx, img_path in enumerate(img_paths, start=1):
            with Image.open(img_path) as img:
                x = tfm(img.convert("RGB")).unsqueeze(0).to(device)
            generated_y = Gen_Y(x)
            save_side_by_side(x, generated_y, out_path_dir / f"{idx:03d}_{img_path.stem}.png")


if __name__ == "__main__":
    run_inference()