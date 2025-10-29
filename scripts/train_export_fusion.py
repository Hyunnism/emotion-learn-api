# api/scripts/train_export_fusion.py
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from pathlib import Path

# Input: 11 dim [arousal_t, stress_t, arousal_f, valence_f, 7 one-hot emosi]
# Output: stress01 (0..1)
class FusionMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(11, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
            nn.Sigmoid(),  # 0..1
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=1.0)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)


def synthetic_batch(bs=1024):
    """
    Data sintetis untuk membuat stress01 ~
    kombinasi dari:
      - stress_t tinggi → stress naik
      - valence_f rendah → stress naik
      - emosi anger/fear/disgust → stress naik
    """
    X = np.random.rand(bs, 11).astype(np.float32)
    arousal_t = X[:, 0]
    stress_t = X[:, 1]
    arousal_f = X[:, 2]
    valence_f = X[:, 3]
    onehot = X[:, 4:]  # 7 kolom, tapi masih random → kita ubah jadi benar-benar one-hot

    # force one-hot keras:
    idx = np.argmax(onehot, axis=1)
    onehot = np.zeros_like(onehot)
    onehot[np.arange(bs), idx] = 1.0

    # skor dasar
    base = 0.55 * stress_t + 0.45 * (1.0 - valence_f)
    # bonus emosi (anger=3, fear=4, disgust=5 → coba tambahkan 0.1)
    anger = onehot[:, 3]
    fear = onehot[:, 4]
    disgust = onehot[:, 5]
    bonus = 0.1 * (anger + fear + disgust)

    y = base + bonus + 0.02*np.random.randn(bs).astype(np.float32)
    y = np.clip(y, 0, 1)

    X[:, 4:] = onehot
    return X, y[:, None]


def main():
    model = FusionMLP()
    model.train()

    opt = optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    EPOCHS = 5
    for ep in range(EPOCHS):
        X, y = synthetic_batch(2048)
        X_t = torch.from_numpy(X)
        y_t = torch.from_numpy(y)

        pred = model(X_t)
        loss = loss_fn(pred, y_t)

        opt.zero_grad()
        loss.backward()
        opt.step()

        if (ep+1) % 1 == 0:
            print(f"epoch {ep+1}/{EPOCHS} | loss={loss.item():.4f}")

    model.eval()

    # export ke ONNX
    out_dir = Path(__file__).resolve().parents[1] / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "fusion_mlp.onnx"

    dummy = torch.randn(2, 11)  # (N,11)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["x"],
        output_names=["stress01"],
        dynamic_axes={"x": {0: "N"}, "stress01": {0: "N"}},
        opset_version=17,
    )
    print(f"[OK] exported {onnx_path}")


if __name__ == "__main__":
    main()
