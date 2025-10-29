# api/scripts/train_export_face.py
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from pathlib import Path

# Model kecil: 6 -> 32 -> 16 -> (head emosi 7 logit, head arousal 1, head valence 1)
class FaceMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(6, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
        )
        self.head_emo = nn.Linear(16, 7)   # logits (tanpa aktivasi)
        self.head_arousal = nn.Sequential(
            nn.Linear(16, 1),
            nn.Sigmoid(),                  # 0..1
        )
        self.head_valence = nn.Sequential(
            nn.Linear(16, 1),
            nn.Sigmoid(),                  # 0..1
        )

        # Inisialisasi ringan biar "masuk akal" sedikit
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=1.0)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        h = self.backbone(x)
        emo_logits = self.head_emo(h)
        arousal = self.head_arousal(h)
        valence = self.head_valence(h)
        return emo_logits, arousal, valence


def synthetic_batch(bs=512):
    """
    Buat data sintetis supaya model punya perilaku 'masuk akal':
    - mean_val tinggi → cenderung joy/valence tinggi
    - mouth_open tinggi → cenderung arousal tinggi
    """
    X = np.random.rand(bs, 6).astype(np.float32)
    mouth_open = X[:, 0]
    mean_val = X[:, 5]

    # Target valence ~ mean_val (agak halus)
    y_val = np.clip(mean_val + 0.05*np.random.randn(bs).astype(np.float32), 0, 1)[:, None]

    # Target arousal ~ mouth_open (agak halus)
    y_aro = np.clip(mouth_open*0.8 + 0.1*np.random.rand(bs).astype(np.float32), 0, 1)[:, None]

    # Target emosi (kelas 7) rule sederhana:
    # joy jika mean_val > 0.65, sad jika mean_val < 0.35, netral selain itu; sisanya jarang muncul
    y_emo = np.zeros((bs,), dtype=np.int64)
    y_emo[mean_val > 0.65] = 1   # joy
    y_emo[mean_val < 0.35] = 2   # sad
    # sisanya netral (0)
    return X, y_aro, y_val, y_emo


def main():
    model = FaceMLP()
    model.train()

    # simple training 3-5 epoch biar 'berperilaku'
    opt = optim.Adam(model.parameters(), lr=1e-3)
    loss_val = nn.MSELoss()
    loss_aro = nn.MSELoss()
    loss_emo = nn.CrossEntropyLoss()

    EPOCHS = 5
    for ep in range(EPOCHS):
        X, y_aro, y_val, y_emo = synthetic_batch(1024)
        X_t = torch.from_numpy(X)
        y_aro_t = torch.from_numpy(y_aro)
        y_val_t = torch.from_numpy(y_val)
        y_emo_t = torch.from_numpy(y_emo)

        emo_logits, aro, val = model(X_t)

        loss = (
            0.5 * loss_aro(aro, y_aro_t) +
            0.5 * loss_val(val, y_val_t) +
            0.3 * loss_emo(emo_logits, y_emo_t)
        )

        opt.zero_grad()
        loss.backward()
        opt.step()

        if (ep+1) % 1 == 0:
            print(f"epoch {ep+1}/{EPOCHS} | loss={loss.item():.4f}")

    model.eval()

    # export ke ONNX
    out_dir = Path(__file__).resolve().parents[1] / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "face_mlp.onnx"

    dummy = torch.randn(2, 6)  # (N,6)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["x"],
        output_names=["emo_logits", "arousal", "valence"],
        dynamic_axes={"x": {0: "N"}, "emo_logits": {0: "N"}, "arousal": {0: "N"}, "valence": {0: "N"}},
        opset_version=17,
    )
    print(f"[OK] exported {onnx_path}")


if __name__ == "__main__":
    main()
