"""Prediksi penyakit daun padi + Grad-CAM untuk satu gambar."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from train_cnn import RiceCNN
from gradcam import GradCAM, overlay_heatmap

ROOT = Path(__file__).resolve().parents[1]
TF = transforms.Compose([transforms.Resize((64, 64)), transforms.ToTensor(), transforms.Normalize([0.5] * 3, [0.5] * 3)])


def load_model():
    ckpt = torch.load(ROOT / "models/daun_padi.pt", map_location="cpu", weights_only=False)
    model = RiceCNN(len(ckpt["classes"]))
    model.load_state_dict(ckpt["state_dict"]); model.eval()
    return model, ckpt["classes"]


def predict(path, save_cam=None):
    model, classes = load_model()
    img = Image.open(path).convert("RGB")
    x = TF(img)
    with torch.no_grad():
        probs = torch.softmax(model(x[None]), dim=1)[0]
    k = int(probs.argmax())
    result = {"file": Path(path).name, "label": classes[k], "confidence": round(float(probs[k]), 4),
              "probabilities": {c: round(float(p), 4) for c, p in zip(classes, probs)}}
    if save_cam:
        cam, _ = GradCAM(model, model.conv2).generate(x[None], class_idx=k)
        base = np.asarray(img.resize((64, 64)), dtype=np.float32) / 255.0
        fig, axes = plt.subplots(1, 2, figsize=(7, 3.4))
        axes[0].imshow(base); axes[0].set_title("Citra asli"); axes[0].axis("off")
        axes[1].imshow(overlay_heatmap(base, cam)); axes[1].set_title(f"Grad-CAM: {classes[k]}"); axes[1].axis("off")
        fig.tight_layout(); fig.savefig(save_cam, dpi=120); plt.close(fig)
        result["gradcam"] = str(save_cam)
    return result


if __name__ == "__main__":
    sample = next((ROOT / "dataset/blast").glob("*.jpg"))
    print(predict(sample, save_cam=ROOT / "gradcam_blast.png"))
