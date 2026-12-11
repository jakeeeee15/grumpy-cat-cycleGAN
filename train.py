from pathlib import Path
import random
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.optim import Adam
from models import Generator, Discriminator
from data import get_dataloaders


class ReplayBuffer:
    def __init__(self, max_size=50):
        self.max_size = max_size
        self.pool = []

    def push_and_pop(self, images):
        out = []
        for img in images:
            img_cpu = img.detach().unsqueeze(0).cpu()
            if len(self.pool) < self.max_size:
                self.pool.append(img_cpu)
                out.append(img_cpu)
            elif random.random() > 0.5:
                idx = random.randrange(self.max_size)
                out.append(self.pool[idx].clone())
                self.pool[idx] = img_cpu
            else:
                out.append(img_cpu)
        return torch.cat(out, dim=0).to(images.device)


def save_side_by_side(x_tensor, y_tensor, out_path):
    x_img = (
        (x_tensor[0].detach().cpu().permute(1, 2, 0) * 0.5 + 0.5)
        .clamp(0, 1)
        .numpy()
        * 255
    ).astype(np.uint8)
    y_img = (
        (y_tensor[0].detach().cpu().permute(1, 2, 0) * 0.5 + 0.5)
        .clamp(0, 1)
        .numpy()
        * 255
    ).astype(np.uint8)
    combined = np.concatenate([x_img, y_img], axis=1)
    Image.fromarray(combined).save(out_path)


def save_checkpoint(path, epoch, Gen_Y, Gen_X, Disc_X, Disc_Y, opt_G, opt_D):
    tmp_path = path.with_suffix(".pth.tmp")
    torch.save(
        {
            "epoch": epoch,
            "Gen_Y": Gen_Y.state_dict(),
            "Gen_X": Gen_X.state_dict(),
            "Disc_X": Disc_X.state_dict(),
            "Disc_Y": Disc_Y.state_dict(),
            "opt_G": opt_G.state_dict(),
            "opt_D": opt_D.state_dict(),
        },
        tmp_path,
    )
    tmp_path.replace(path)


def train_step(
    Gen_Y: Generator,
    Gen_X: Generator,
    Disc_X: Discriminator,
    Disc_Y: Discriminator,
    X,
    Y,
    opt_G,
    opt_D,
    mse,
    l1,
    poolA=None,
    poolB=None,
    gamma=10.0,
    lambda_id=5.0,
    update_d=True,
):
    opt_G.zero_grad(set_to_none=True)

    generated_y = Gen_Y(X)
    generated_x = Gen_X(Y)

    disc_generated_x = Disc_X(generated_x)
    disc_generated_y = Disc_Y(generated_y)

    gan_loss_G = mse(disc_generated_x, torch.ones_like(disc_generated_x)) + mse(
        disc_generated_y, torch.ones_like(disc_generated_y)
    )

    recon_x = Gen_X(generated_y)
    recon_y = Gen_Y(generated_x)

    cycle_loss = l1(recon_x, X) + l1(recon_y, Y)
    id_loss = l1(Gen_X(X), X) + l1(Gen_Y(Y), Y)

    total_G_loss = gan_loss_G + gamma * cycle_loss + lambda_id * id_loss
    total_G_loss.backward()
    opt_G.step()

    fake_x = poolA.push_and_pop(generated_x) if poolA is not None else generated_x.detach()
    fake_y = poolB.push_and_pop(generated_y) if poolB is not None else generated_y.detach()

    disc_real_x = Disc_X(X)
    disc_fake_x = Disc_X(fake_x)
    disc_real_y = Disc_Y(Y)
    disc_fake_y = Disc_Y(fake_y)

    loss_D_x = 0.5 * (
        mse(disc_fake_x, torch.zeros_like(disc_fake_x))
        + mse(disc_real_x, torch.ones_like(disc_real_x))
    )
    loss_D_y = 0.5 * (
        mse(disc_fake_y, torch.zeros_like(disc_fake_y))
        + mse(disc_real_y, torch.ones_like(disc_real_y))
    )
    loss_D = loss_D_x + loss_D_y

    if update_d:
        opt_D.zero_grad(set_to_none=True)
        loss_D.backward()
        opt_D.step()


    return total_G_loss.item(), loss_D.item(), cycle_loss.item()


def run_training(
    epochs=400,
    resume_from="models/cyclegan_epoch_250.pth",
    gamma=10.0,
    lambda_id=5.0,
    lr_g=5e-5,
    lr_d=5e-5,
    d_every=2,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    Gen_Y = Generator(256).to(device)
    Gen_X = Generator(256).to(device)
    Disc_X = Discriminator().to(device)
    Disc_Y = Discriminator().to(device)

    opt_G = Adam(
        list(Gen_Y.parameters()) + list(Gen_X.parameters()), lr=lr_g, betas=(0.5, 0.999)
    )
    opt_D = Adam(
        list(Disc_X.parameters()) + list(Disc_Y.parameters()), lr=lr_d, betas=(0.5, 0.999)
    )

    mse = nn.MSELoss()
    l1 = nn.L1Loss()

    loaderA, loaderB = get_dataloaders()
    poolA = ReplayBuffer(50)
    poolB = ReplayBuffer(50)

    ckpt_dir = Path("models")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    sample_dir = Path("samples")
    sample_dir.mkdir(parents=True, exist_ok=True)
    fixed_x = next(iter(loaderA)).to(device)

    start_epoch = 1
    if resume_from is not None:
        ckpt = torch.load(resume_from, map_location=device)
        Gen_Y.load_state_dict(ckpt["Gen_Y"])
        Gen_X.load_state_dict(ckpt["Gen_X"])
        Disc_X.load_state_dict(ckpt["Disc_X"])
        Disc_Y.load_state_dict(ckpt["Disc_Y"])
        if "opt_G" in ckpt:
            opt_G.load_state_dict(ckpt["opt_G"])
            for group in opt_G.param_groups:
                group["lr"] = lr_g
        if "opt_D" in ckpt:
            opt_D.load_state_dict(ckpt["opt_D"])
            for group in opt_D.param_groups:
                group["lr"] = lr_d
        start_epoch = ckpt.get("epoch", 270) + 1

    global_step = 0
    for epoch in range(start_epoch, epochs + 1):
        Gen_Y.train()
        Gen_X.train()
        Disc_X.train()
        Disc_Y.train()

        for step, (X, Y) in enumerate(zip(loaderA, loaderB)):
            global_step += 1
            X = X.to(device)
            Y = Y.to(device)
            update_d = (global_step % d_every) == 0

            g_loss, d_loss, cycle_loss = train_step(
                Gen_Y,
                Gen_X,
                Disc_X,
                Disc_Y,
                X,
                Y,
                opt_G,
                opt_D,
                mse,
                l1,
                poolA=poolA,
                poolB=poolB,
                gamma=gamma,
                lambda_id=lambda_id,
                update_d=update_d,
            )

            if step % 50 == 0:
                print(
                    f"Epoch {epoch}/{epochs} | Step {step} | "
                    f"G: {g_loss:.3f} | D: {d_loss:.3f} | Cyc: {cycle_loss:.3f}"
                )

        if epoch % 10 == 0:
            save_checkpoint(
                ckpt_dir / f"cyclegan_epoch_{epoch}.pth",
                epoch,
                Gen_Y,
                Gen_X,
                Disc_X,
                Disc_Y,
                opt_G,
                opt_D,
            )
            Gen_Y.eval()
            with torch.no_grad():
                sample_y = Gen_Y(fixed_x)
            save_side_by_side(fixed_x, sample_y, sample_dir / f"epoch_{epoch}.png")


if __name__ == "__main__":
    run_training(
        epochs=400,
        resume_from="models/cyclegan_epoch_270.pth",
        gamma=10.0,
        lambda_id=5.0,
        lr_g=5e-5,
        lr_d=5e-5,
        d_every=2,
    )