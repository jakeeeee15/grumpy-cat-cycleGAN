import base64
import io
from pathlib import Path
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from PIL import Image
import torch
from torchvision import transforms
from models import Generator

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

CKPT_PATH = Path("models/cyclegan_epoch_310.pth")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
Gen_Y = Generator(256).to(DEVICE)
Gen_X = Generator(256).to(DEVICE)
Gen_Y.load_state_dict(ckpt["Gen_Y"])
Gen_X.load_state_dict(ckpt["Gen_X"])
Gen_Y.eval()
Gen_X.eval()

tfm = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])


def tensor_to_b64(t: torch.Tensor) -> str:
    rgb = ((t.squeeze(0).cpu().permute(1, 2, 0) * 0.5 + 0.5).clamp(0, 1).numpy() * 255).astype("uint8")
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")


@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    return Path("index.html").read_text(encoding="utf-8")


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "checkpoint": str(CKPT_PATH),
        "epoch": ckpt.get("epoch", 310),
        "device": str(DEVICE),
    }


@app.post("/translate")
async def translate(file: UploadFile = File(...), direction: str = Form("A2B")):
    if direction not in ("A2B", "B2A"):
        raise HTTPException(status_code=400, detail="direction must be A2B or B2A")

    raw = await file.read()
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    resized_input = img.resize((256, 256), Image.Resampling.BILINEAR)

    in_buf = io.BytesIO()
    resized_input.save(in_buf, format="PNG")
    input_b64 = "data:image/png;base64," + base64.b64encode(in_buf.getvalue()).decode("utf-8")

    x = tfm(img).unsqueeze(0).to(DEVICE)
    model = Gen_Y if direction == "A2B" else Gen_X

    with torch.no_grad():
        out = model(x)

    return {
        "direction": direction,
        "generator": "Gen_Y" if direction == "A2B" else "Gen_X",
        "device": str(DEVICE),
        "input_image": input_b64,
        "output_image": tensor_to_b64(out),
    }