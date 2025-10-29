# api/scripts/test_onnx.py
import numpy as np
import onnxruntime as ort
from pathlib import Path

models_dir = Path(__file__).resolve().parents[1] / "models"

def test_face():
    sess = ort.InferenceSession(str(models_dir / "face_mlp.onnx"), providers=["CPUExecutionProvider"])
    x = np.random.rand(4,6).astype(np.float32)
    out = sess.run(None, {"x": x})
    emo_logits, aro, val = out
    print("face_mlp:", emo_logits.shape, aro.shape, val.shape)

def test_fusion():
    sess = ort.InferenceSession(str(models_dir / "fusion_mlp.onnx"), providers=["CPUExecutionProvider"])
    x = np.random.rand(4,11).astype(np.float32)
    out = sess.run(None, {"x": x})
    stress = out[0]
    print("fusion_mlp:", stress.shape, stress.min(), stress.max())

if __name__ == "__main__":
    test_face()
    test_fusion()
