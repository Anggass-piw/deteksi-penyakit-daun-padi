"""Pelatihan CNN sederhana untuk klasifikasi penyakit daun padi (blast, blight, healthy)."""
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parents[1]


class RiceCNN(nn.Module):
    def __init__(self, n_classes=3):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 8, 3, padding=1)
        self.conv2 = nn.Conv2d(8, 16, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(16 * 16 * 16, 64)
        self.fc2 = nn.Linear(64, n_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.flatten(1)
        return self.fc2(F.relu(self.fc1(x)))


def build_transforms(size=64):
    return transforms.Compose([transforms.Resize((size, size)),
                               transforms.RandomHorizontalFlip(),
                               transforms.RandomRotation(10),
                               transforms.ToTensor(),
                               transforms.Normalize([0.5] * 3, [0.5] * 3)])


def train(epochs=12, seed=42):
    torch.manual_seed(seed); np.random.seed(seed)
    ds = datasets.ImageFolder(ROOT / "dataset", transform=build_transforms())
    n_val = max(1, int(0.2 * len(ds)))
    train_ds, val_ds = random_split(ds, [len(ds) - n_val, n_val], generator=torch.Generator().manual_seed(seed))
    train_dl = DataLoader(train_ds, batch_size=16, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=16)
    model = RiceCNN(len(ds.classes))
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    lossf = nn.CrossEntropyLoss()
    for _ in range(epochs):
        model.train()
        for x, y in train_dl:
            opt.zero_grad(); loss = lossf(model(x), y); loss.backward(); opt.step()
    model.eval(); correct = total = 0
    with torch.no_grad():
        for x, y in val_dl:
            correct += int((model(x).argmax(1) == y).sum()); total += len(y)
    (ROOT / "models").mkdir(exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "classes": ds.classes}, ROOT / "models/daun_padi.pt")
    (ROOT / "models/training_log.json").write_text(json.dumps({"val_acc": round(correct / total, 3), "n_train": len(train_ds), "n_val": len(val_ds)}))
    return {"val_acc": round(correct / total, 3), "classes": ds.classes}


if __name__ == "__main__":
    print("hasil training:", train())
