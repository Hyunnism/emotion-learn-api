# api/main.py
from fastapi import FastAPI, WebSocket
from starlette.websockets import WebSocketDisconnect, WebSocketState
from fastapi.responses import JSONResponse
from collections import deque
from pathlib import Path
from typing import Optional, Dict, Any, Tuple, List

import numpy as np
import cv2
import time
import asyncio
import math
import sys

try:
    import mediapipe as mp
except Exception:
    mp = None

# ===== ONNXRuntime =====
ort = None
try:
    import onnxruntime as ort  # type: ignore
    print("[ONNX] onnxruntime import OK:", getattr(ort, "__version__", "unknown"))
    try:
        print("[ONNX] providers:", ort.get_available_providers())
    except Exception as e:
        print("[ONNX] get_available_providers() error:", repr(e))
except Exception as e:
    print("[ONNX] import error:", repr(e))
    ort = None

app = FastAPI()

# ================== Keystrokes state =================
keys_times = deque(maxlen=2000)
def keystrokes_per_sec(now: float) -> float:
    while keys_times and (now - keys_times[0]) > 1.0:
        keys_times.popleft()
    return float(len(keys_times))

# ================== MediaPipe =================
face_mesh = None
if mp is not None:
    try:
        mp_face = mp.solutions.face_mesh
        # Naikkan deteksi agar landmark lebih stabil (kurangi noise marah/sedih palsu)
        face_mesh = mp_face.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,  # ↑
            min_tracking_confidence=0.55,  # ↑
        )
        print("[Extractor] MediaPipe FaceMesh aktif")
    except Exception as e:
        face_mesh = None
        print("[Extractor] Gagal init MediaPipe, fallback. Error:", e)
else:
    print("[Extractor] mediapipe tidak ditemukan, pakai fallback extractor.")

# ================== ONNX Sessions =================
EMOS = ["neutral", "joy", "sad", "anger", "fear", "disgust", "surprise"]
EMO_IDX = {e:i for i,e in enumerate(EMOS)}

def model_path(rel: str) -> Path:
    here = Path(__file__).resolve()
    return (here.parent / "models" / rel).resolve()

print("[ONNX] face model path:", model_path("face_mlp.onnx"))
print("[ONNX] fusion model path:", model_path("fusion_mlp.onnx"))

def try_session(path: Path):
    reasons = []
    if ort is None:
        reasons.append("onnxruntime import failed")
    if not path.exists():
        reasons.append(f"model not found at {path}")
    if reasons:
        print(f"[ONNX] skip {path.name}: " + " | ".join(reasons))
        return None
    try:
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        print(f"[ONNX] loaded {path.name} | providers={sess.get_providers()}")
        return sess
    except Exception as e:
        print(f"[ONNX] failed {path.name}: {e}")
        return None

face_sess  = try_session(model_path("face_mlp.onnx"))
fusion_sess = try_session(model_path("fusion_mlp.onnx"))
print("[ONNX] face_mlp:", "ON" if face_sess else "OFF")
print("[ONNX] fusion_mlp:", "ON" if fusion_sess else "OFF")

# ================== Math & image utils =================
def softmax_1d(z: np.ndarray, T: float = 1.0) -> np.ndarray:
    z = z.astype(np.float64)
    if T <= 0: T = 1.0
    z = z / T
    z = z - np.max(z)
    e = np.exp(z)
    return e / (np.sum(e) + 1e-12)

def entropy(p: np.ndarray) -> float:
    p = np.clip(p, 1e-9, 1.0)
    return float(-(p * np.log(p)).sum())

# --- Cached preprocess operators (lebih “aman” ke kulit/alis) ---
_CLAHE = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8,8))  # ↓ clipLimit agar alis tak over-contrast
def enhance_gray(gray: np.ndarray) -> np.ndarray:
    gf = gray.astype(np.float32) / 255.0
    m = float(np.mean(gf) + 1e-6)
    # Gamma adaptif yang tak agresif
    gamma = np.clip(math.log(0.6) / math.log(m), 0.7, 1.8)
    gf = np.clip(gf ** gamma, 0.0, 1.0)
    g8 = np.uint8(np.clip(gf * 255.0, 0, 255))
    g8 = _CLAHE.apply(g8)
    # Bilateral yang sedikit lebih ringan
    g8 = cv2.bilateralFilter(g8, 5, 30, 30)
    return g8

haar_face = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

LM = {
    "oval":  [10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109],
    "lips_outer": [61,146,91,181,84,17,314,405,321,375,291,308,61],
    "lips_inner": [78,95,88,178,87,14,317,402,318,324,308,191,78],
    "eyeL":  [33,160,158,133,153,144,163,7,33],
    "eyeR":  [263,387,385,362,380,373,390,249,263],
    "browL": [70,63,105,66],
    "browR": [336,296,334,293],
    "nose":  [1,2,98,327],
}

AV_PRIOR = {
    "neutral":  (0.50, 0.50),
    "joy":      (0.75, 0.72),
    "sad":      (0.35, 0.25),
    "anger":    (0.70, 0.30),   # ↓ sedikit (kurangi bias marah)
    "fear":     (0.70, 0.30),   # ↑ valence agar tak terlalu negatif default
    "disgust":  (0.55, 0.28),
    "surprise": (0.78, 0.60),
}

def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))

def extract_face_features(gray_src: np.ndarray):
    gray = enhance_gray(gray_src)
    h, w = gray.shape[:2]
    mean_val = float(np.mean(gray)) / 255.0

    if face_mesh is not None:
        try:
            rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
            res = face_mesh.process(rgb)
            if not res.multi_face_landmarks:
                return {"ok": False}
            lm = res.multi_face_landmarks[0].landmark

            def xy(i: int):
                return np.array([lm[i].x * w, lm[i].y * h], dtype=np.float32)
            def xy_norm(i: int):
                return (float(lm[i].x), float(lm[i].y))

            # Titik penting
            L_eye_outer, R_eye_outer = xy(33), xy(263)
            IOD = max(1.0, _dist(L_eye_outer, R_eye_outer))  # Inter-Ocular Distance

            top_lip, bot_lip = xy(13), xy(14)
            left_eye_top, left_eye_bot = xy(159), xy(145)
            right_eye_top, right_eye_bot = xy(386), xy(374)
            eye_left_ctr, eye_right_ctr = (xy(33)+xy(133))/2.0, (xy(362)+xy(263))/2.0
            brow_left, brow_right = xy(70), xy(300)

            mouth_L, mouth_R = xy(61), xy(291)
            innerL, innerR = xy(66), xy(296)

            # Normalisasi semua metrik dengan IOD agar skala-invariant
            mouth_open = _dist(top_lip, bot_lip) / IOD
            eye_left_open  = _dist(left_eye_top, left_eye_bot) / IOD
            eye_right_open = _dist(right_eye_top, right_eye_bot) / IOD
            eye_asym  = abs(eye_left_open - eye_right_open)
            # brow_raise: jarak pusat mata ke alis (semakin kecil => alis turun/tegang)
            brow_raise = ((eye_left_ctr[1]-brow_left[1]) + (eye_right_ctr[1]-brow_right[1])) / (2.0*IOD)

            mouth_w = _dist(mouth_R, mouth_L) / IOD
            lip_mid = (top_lip + bot_lip) / 2.0
            corners_y = (mouth_L[1] + mouth_R[1]) * 0.5
            # Upturn (semakin positif = senyum): bibir tengah turun terhadap sudut bibir
            smile_upturn = (corners_y - lip_mid[1]) / IOD  # y turun ke atas, jadi corners_y < lip_mid saat tersenyum → nilai positif
            # Furrow: jarak inner brow (lebih kecil → dahi berkerut)
            brow_furrow = _dist(innerR, innerL) / IOD

            feats = np.array([
                mouth_open, eye_left_open, eye_right_open, eye_asym, brow_raise, mean_val
            ], dtype=np.float32)

            pts = np.array([[lm[i].x, lm[i].y] for i in range(468)], dtype=np.float32)
            xmin, ymin = np.clip(pts.min(axis=0), 0, 1)
            xmax, ymax = np.clip(pts.max(axis=0), 0, 1)
            face_area = float((xmax - xmin) * (ymax - ymin))

            overlay = {
                "mesh": {
                    "pts": [xy_norm(i) for i in range(468)],
                    "paths": {k: [xy_norm(i) for i in idxs] for k, idxs in LM.items()}
                }
            }
            extras = {
                "smile_upturn": float(smile_upturn),
                "mouth_w_norm": float(mouth_w),
                "brow_furrow_norm": float(brow_furrow),
                "eye_open_avg": float((eye_left_open + eye_right_open) * 0.5),
            }
            return {"ok": True, "x": feats, "overlay": overlay, "extras": extras, "face_area": face_area}
        except Exception:
            pass

    # Fallback (tanpa landmark halus) — tetap norm dengan ukuran wajah agar tak terlalu nyampah
    faces = []
    try:
        faces = haar_face.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=3, minSize=(64,64))
        if len(faces) == 0:
            faces = haar_face.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=2, minSize=(56,56))
    except Exception:
        faces = []

    mouth_open = eye_left_open = eye_right_open = eye_asym = brow_raise = 0.0
    overlay = None
    extras = None
    face_area = None

    if len(faces):
        (x, y, fw, fh) = max(faces, key=lambda r: r[2]*r[3])
        face_area = float((fw * fh) / (w * h + 1e-6))
        roi = gray[y:y+fh, x:x+fw]
        IODa = max(1.0, fw)  # kira-kira
        low = roi[int(fh*0.55):, :]
        mouth_open = float(np.std(cv2.Scharr(low, cv2.CV_32F, 1, 0))) / (255.0 * (IODa/100.0)) if low.size else 0.0
        top = roi[:int(fh*0.45), :]
        eye_left_open  = float(np.mean(top[:, :int(fw*0.5)])) / (255.0 * (IODa/100.0)) if top.size else 0.0
        eye_right_open = float(np.mean(top[:, int(fw*0.5):])) / (255.0 * (IODa/100.0)) if top.size else 0.0
        eye_asym = abs(eye_left_open - eye_right_open)
        overlay = {
            "rect": [
                (x / w, y / h),
                ((x+fw) / w, y / h),
                ((x+fw) / w, (y+fh) / h),
                (x / w, (y+fh) / h),
                (x / w, y / h),
            ]
        }
        mouth_w_norm = float(fw / max(IODa, 1.0)) * 0.4
        smile_upturn = 0.0
        brow_furrow_norm = 0.24
        eye_open_avg = (eye_left_open + eye_right_open) * 0.5
        extras = {
            "smile_upturn": float(smile_upturn),
            "mouth_w_norm": float(mouth_w_norm),
            "brow_furrow_norm": float(brow_furrow_norm),
            "eye_open_avg": float(eye_open_avg),
        }

    feats = np.array([mouth_open, eye_left_open, eye_right_open, eye_asym, brow_raise, mean_val], dtype=np.float32)
    return {"ok": len(faces) > 0, "x": feats, "overlay": overlay, "extras": extras, "face_area": face_area}

def normalize_features(xx_raw: np.ndarray, mv_offset: float = 0.0,
                       base: Optional[np.ndarray] = None,
                       sensitivity_gain: float = 1.25) -> np.ndarray:
    # Sedikit turunkan gain agar tidak meledak ke marah/sedih
    mo, el, er, ea, br, mv = map(float, xx_raw)
    mv_corr = np.clip(mv - mv_offset, 0.0, 1.0)
    if base is not None:
        mo = max(0.0, mo - float(base[0]))
        el = max(0.0, el - float(base[1]))
        er = max(0.0, er - float(base[2]))
        br = max(0.0, br - float(base[4]))
    g = max(1.0, sensitivity_gain)
    mo_n = np.tanh(mo * (26.0 * g))
    el_n = np.tanh(el * (18.0 * g))
    er_n = np.tanh(er * (18.0 * g))
    ea_n = np.tanh(ea * (14.0 * (0.8 + 0.2*g)))
    # br_n: jangan terlalu agresif (bobot marah turun)
    br_n = np.clip((0.10 - br) * (3.2), 0.0, 1.0)
    mv_n = mv_corr
    return np.array([mo_n, el_n, er_n, ea_n, br_n, mv_n], dtype=np.float32)

class LogitSmoother:
    # Lebih responsif untuk transisi senyum
    def __init__(self, n_classes: int, alpha: float = 0.70, min_hold: float = 0.15, margin: float = 0.02):
        self.alpha = alpha
        self.state: Optional[np.ndarray] = None
        self.label: Optional[int] = None
        self.last_change_t = 0.0
        self.min_hold = min_hold
        self.margin = margin

    def push(self, logits: np.ndarray, t: float) -> Tuple[np.ndarray, int, np.ndarray]:
        if self.state is None:
            self.state = logits.astype(np.float32)
        else:
            self.state = self.alpha * logits + (1.0 - self.alpha) * self.state
        # Suhu sedikit lebih tinggi agar tidak overconfident
        probs = softmax_1d(self.state, T=0.95)
        top = int(np.argmax(probs))
        if self.label is None:
            self.label = top
            self.last_change_t = t
            return self.state, self.label, probs
        if top != self.label:
            p_sorted = np.sort(probs)[::-1]
            margin = float(p_sorted[0] - p_sorted[1])
            hold_ok = (t - self.last_change_t) > self.min_hold
            if margin >= self.margin and hold_ok:
                self.label = top
                self.last_change_t = t
        return self.state, self.label, probs

def to_percent(x: float, mu_user: float = 0.5, sigma: float = 0.18) -> int:
    s = sigma if sigma > 1e-6 else 0.18
    z = (x - mu_user) / s
    sig = 1.0 / (1.0 + math.exp(-z))
    return int(round(sig * 100))

def clamp01(x: float) -> float:
    return float(max(0.0, min(1.0, x)))

def classify_action_geom(xx_norm: np.ndarray,
                         extras: Optional[Dict[str, float]],
                         valence_f: Optional[float] = None) -> Tuple[str, float]:
    # Aksi ringan untuk UI live (independen dari emosi ONNX)
    mo, el, er, ea, br, _ = xx_norm
    ex = extras or {}
    smile_upturn = float(ex.get("smile_upturn", 0.0))
    mouth_w_norm = float(ex.get("mouth_w_norm", 0.0))
    brow_furrow  = ex.get("brow_furrow_norm", None)
    eye_open     = float(ex.get("eye_open_avg", (el + er) * 0.5))

    # Skor senyum: upturn + pelebaran mulut + sedikit kontribusi mata
    smile_score = (
        0.58 * max(0.0, smile_upturn * 7.0) +
        0.32 * max(0.0, (mouth_w_norm - 0.38) * 4.0) +
        0.10 * max(0.0, eye_open - 0.12)
    )
    # Marah: perlu furrow yang jelas + valence rendah
    val_neg = 0.0 if valence_f is None else max(0.0, (0.58 - float(valence_f)) * 2.2)
    bf_sig = 0.0 if brow_furrow is None else max(0.0, (0.22 - float(brow_furrow)) * 6.0)
    anger_score = 0.60*bf_sig + 0.25*br + 0.15*(ea * 1.0) + 0.25*val_neg

    # Sedih: mata agak mengecil + mulut tidak terbuka + tidak ada upturn
    sad_score   = 0.55*max(0.0, 0.14 - eye_open) + 0.25*max(0.0, 0.08 - mo) + 0.20*max(0.0, 0.002 - smile_upturn)

    scores = {
        "senyum": min(1.0, smile_score),
        "marah":  min(1.0, anger_score),
        "sedih":  min(1.0, sad_score),
        "netral": 0.0,
    }
    label = max(scores.items(), key=lambda kv: kv[1])[0]
    conf  = float(scores[label])

    # Anti false-positive marah jika ada indikasi senyum
    if label == "marah" and scores["senyum"] >= 0.35 and scores["marah"] < 0.6:
        label, conf = "senyum", float(scores["senyum"])

    # Hysteresis akan urus pergantian label minor
    if conf < 0.24:
        label, conf = "netral", 1.0 - conf
    return label, conf

class ActionHysteresis:
    def __init__(self, hold: float = 0.12):
        self.label = "netral"
        self.t_last = 0.0
        self.hold = hold
    def update(self, new_label: str, conf: float, t: float) -> str:
        if new_label != self.label and conf >= 0.30 and (t - self.t_last) > self.hold:
            self.label = new_label
            self.t_last = t
        return self.label

@app.get("/health")
async def health():
    return JSONResponse({
        "ok": True,
        "py": sys.version,
        "face_mlp": bool(face_sess),
        "fusion_mlp": bool(fusion_sess)
    })

# ================== WebSocket: Frames =================
@app.websocket("/ws/frames")
async def ws_frames(ws: WebSocket):
    await ws.accept()

    mu_user = 0.5
    try:
        q_mu = ws.query_params.get("mu")
        if q_mu is not None:
            mu_user = float(q_mu)
            if not (0.0 <= mu_user <= 1.0):
                mu_user = 0.5
    except Exception:
        mu_user = 0.5
    sigma_global = 0.18

    calib_mv_sum = 0.0
    calib_mv_n = 0
    mv_offset = 0.0
    calib_deadline = time.monotonic() + 2.0

    smoother = LogitSmoother(n_classes=len(EMOS), alpha=0.70, min_hold=0.15, margin=0.02)

    av_ema = None
    av_alpha = 0.44
    mu_alpha = 0.01

    last_overlay_send = 0.0
    action_hys = ActionHysteresis(hold=0.12)

    feat_base = np.zeros((6,), dtype=np.float32)
    base_n = 0
    base_deadline = time.monotonic() + 1.5
    base_alpha = 0.2

    try:
        while True:
            ev = await ws.receive()
            if "bytes" in ev and ev["bytes"] is not None:
                data = ev["bytes"]
            elif "text" in ev and ev["text"] is not None:
                if ev["text"].strip() == '{"type":"bye"}' or ev["text"].strip().lower() == "bye":
                    break
                else:
                    continue
            else:
                continue

            if not data:
                continue

            arr = np.frombuffer(data, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            gray0 = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

            fx = extract_face_features(gray0)
            emo, arousal_f, valence_f = "neutral", 0.5, 0.5
            overlay = fx.get("overlay", None) if fx else None
            extras = fx.get("extras", None) if fx else None
            face_area = fx.get("face_area", None) if fx else None
            tnow = time.monotonic()

            face_ok = bool(fx and fx["ok"])
            quality = None
            if face_area is not None:
                mean_val = float(np.mean(enhance_gray(gray0))) / 255.0
                quality = float(np.clip(0.65*min(1.0, face_area*6.0) + 0.35*min(1.0, mean_val*1.6), 0.0, 1.0))

            if face_ok:
                xx_raw = fx["x"].astype(np.float32)

                if tnow < base_deadline:
                    if base_n == 0:
                        feat_base = xx_raw.copy()
                        base_n = 1
                    else:
                        feat_base = base_alpha * xx_raw + (1.0 - base_alpha) * feat_base
                        base_n += 1

                xx = normalize_features(xx_raw, mv_offset=mv_offset, base=(feat_base if base_n>0 else None), sensitivity_gain=1.25)

                if tnow < calib_deadline:
                    mv = float(xx_raw[5])
                    calib_mv_sum += mv
                    calib_mv_n += 1
                    if calib_mv_n >= 4:
                        mv_offset = (calib_mv_sum / calib_mv_n) - 0.5

                onehot = np.zeros((7,), dtype=np.float32); onehot[0] = 1.0
                if face_sess:
                    try:
                        inp = face_sess.get_inputs()[0].name
                        outs = face_sess.run(None, {inp: xx.reshape(1, -1)})
                        if len(outs) >= 3:
                            emo_logits = np.array(outs[0]).reshape(-1).astype(np.float32)
                            sm_logits, chosen, probs = smoother.push(emo_logits, tnow)

                            conf = float(probs[chosen])
                            ent = entropy(probs)
                            emo = EMOS[int(chosen)]

                            # --- JOY PROMOTION & FALSE-NEGATIVE FIXES ---
                            mo_n, el_n, er_n, ea_n, br_n, _ = xx
                            eye_open = (el_n + er_n) / 2.0
                            ex = extras or {}
                            smile_upturn = float(ex.get("smile_upturn", 0.0))
                            mouth_w_norm = float(ex.get("mouth_w_norm", 0.0))
                            brow_furrow_norm = float(ex.get("brow_furrow_norm", 0.24))

                            smile_geom = (
                                0.62 * max(0.0, smile_upturn * 7.0) +
                                0.28 * max(0.0, (mouth_w_norm - 0.38) * 4.0) +
                                0.10 * max(0.0, eye_open - 0.12)
                            )

                            # Surprise stricter
                            if emo == "surprise":
                                if not (mo_n > 0.58 and eye_open > 0.30 and br_n < 0.68):
                                    alt = int(np.argsort(probs)[-2])
                                    emo = EMOS[alt] if (conf < 0.62 or ent > 1.55) else "neutral"

                            # Neutral to neighbor with activity
                            if emo == "neutral":
                                order = np.argsort(probs)
                                top1, top2 = order[-1], order[-2]
                                p1, p2 = float(probs[top1]), float(probs[top2])
                                activity = (mo_n > 0.15) or (eye_open > 0.16) or (ea_n > 0.06) or (br_n < 0.85)
                                if activity and (p1 - p2) <= 0.06:
                                    emo = EMOS[int(top2)]

                            # If smile geometry strong, promote to joy unless model VERY confident otherwise
                            if smile_geom >= 0.42 and not (emo == "joy" and conf >= 0.55):
                                # Jangan override jika model ekstrem pada anger dengan furrow kuat
                                strong_anger = (emo == "anger") and (brow_furrow_norm < 0.19) and (conf >= 0.65)
                                if not strong_anger:
                                    emo = "joy"

                            # Reduce anger/fear if inconsistent with smile geometry
                            if emo in ("anger", "fear") and smile_geom >= 0.38 and conf < 0.70:
                                emo = "joy" if smile_geom >= 0.50 else "neutral"

                            # Sad requires low eye openness and no smile
                            if emo == "sad" and (eye_open > 0.16 or smile_geom >= 0.30):
                                emo = "neutral" if conf < 0.65 else emo

                            # Blend arousal/valence with priors of corrected emo
                            a_m = float(np.clip(np.array(outs[1]).reshape(-1)[0], 0, 1))
                            v_m = float(np.clip(np.array(outs[2]).reshape(-1)[0], 0, 1))
                            a_p, v_p = AV_PRIOR.get(emo, (0.5, 0.5))
                            # Jika lingkungan gelap (mean rendah), kurangi efek furrow → valence sedikit dinaikkan
                            if float(xx_raw[5]) < 0.35:
                                v_p = min(1.0, v_p + 0.06)
                            a_blend = 0.76 * a_m + 0.24 * a_p
                            v_blend = 0.78 * v_m + 0.22 * v_p

                            if av_ema is None:
                                av_ema = np.array([a_blend, v_blend], dtype=np.float32)
                            else:
                                av_ema = av_alpha * np.array([a_blend, v_blend], dtype=np.float32) + (1-av_alpha) * av_ema
                            arousal_f, valence_f = float(av_ema[0]), float(av_ema[1])

                            # Lembutkan onehot agar fusion lebih stabil
                            probs_T = softmax_1d(sm_logits, T=0.92)
                            probs_soft = np.clip(probs_T, 0.02, 1.0)
                            probs_soft /= probs_soft.sum()
                            onehot = probs_soft.astype(np.float32)
                        else:
                            mo_n, el_n, er_n, ea_n, br_n, _ = xx
                            eye_open = (el_n + er_n) / 2.0
                            arousal_f = float(np.clip(mo_n * 0.9 + ((el_n+er_n)*0.3), 0, 1))
                            valence_f = float(np.clip(0.58 - 0.30*br_n, 0, 1))
                    except Exception:
                        mo_n, el_n, er_n, ea_n, br_n, _ = xx
                        eye_open = (el_n + er_n) / 2.0
                        # fallback heuristik
                        if mo_n > 0.30 and eye_open > 0.20:
                            emo = "joy"
                        elif br_n > 0.75 and ea_n > 0.16:
                            emo = "anger"
                        elif mo_n < 0.10 and eye_open < 0.15:
                            emo = "sad"
                        else:
                            emo = "neutral"
                        arousal_f = float(np.clip(mo_n * 0.9 + ((el_n+er_n)*0.3), 0, 1))
                        valence_f = float(np.clip(0.58 - 0.30*br_n, 0, 1))
                        onehot = np.zeros((7,), dtype=np.float32); onehot[EMO_IDX[emo]] = 1.0
                else:
                    # Tanpa model: heuristik konservatif
                    mo_n, el_n, er_n, ea_n, br_n, _ = normalize_features(xx_raw, mv_offset=mv_offset, base=(feat_base if base_n>0 else None), sensitivity_gain=1.25)
                    eye_open = (el_n + er_n) / 2.0
                    emo = "neutral"
                    if mo_n > 0.30 and eye_open > 0.20:
                        emo = "joy"
                    elif br_n > 0.75 and ea_n > 0.16:
                        emo = "anger"
                    elif mo_n < 0.10 and eye_open < 0.15:
                        emo = "sad"
                    arousal_f = float(np.clip(mo_n * 0.9 + (eye_open*0.3), 0, 1))
                    valence_f = float(np.clip(0.58 - 0.30*br_n, 0, 1))
                    onehot = np.zeros((7,), dtype=np.float32); onehot[EMO_IDX[emo]] = 1.0
            else:
                emo, arousal_f, valence_f = "neutral", 0.5, 0.5
                onehot = np.zeros((7,), dtype=np.float32); onehot[0] = 1.0
                extras = None

            now = time.monotonic()
            kps = min(1.0, keystrokes_per_sec(now) / 8.0)
            arousal_t = kps
            stress_t = 0.6 * kps + 0.4 * abs(valence_f - 0.5) * 2.0
            stress_t = float(np.clip(stress_t, 0, 1))

            fuse = np.concatenate([[arousal_t, stress_t, arousal_f, valence_f], onehot]).astype(np.float32)[None, :]

            if fusion_sess:
                try:
                    inp = fusion_sess.get_inputs()[0].name
                    out = fusion_sess.run(None, {inp: fuse})[0]
                    stress01 = float(np.clip(np.array(out).reshape(-1)[0], 0, 1))
                except Exception:
                    stress01 = float(np.clip(0.5 * stress_t + 0.5 * (1.0 - valence_f), 0, 1))
            else:
                stress01 = float(np.clip(0.5 * stress_t + 0.5 * (1.0 - valence_f), 0, 1))

            mu_user = float((1 - mu_alpha) * mu_user + mu_alpha * stress01)
            stress_pct = to_percent(stress01, mu_user=mu_user, sigma=sigma_global)

            if face_ok:
                xx_norm = normalize_features(fx["x"].astype(np.float32), mv_offset=mv_offset, base=(feat_base if base_n>0 else None), sensitivity_gain=1.25)
            else:
                xx_norm = np.zeros((6,), dtype=np.float32)
            a_label_raw, a_conf = classify_action_geom(xx_norm, extras, valence_f=valence_f)
            a_label = action_hys.update(a_label_raw, a_conf, tnow)

            send_overlay = None
            if overlay is not None and (now - last_overlay_send) > 0.05:  # ~20 fps overlay
                send_overlay = overlay
                last_overlay_send = now

            payload: Dict[str, Any] = {
                "stress": round(stress01, 3),
                "stress_pct": stress_pct,
                "emotion": emo,
                "arousal": round(arousal_f, 3),
                "valence": round(valence_f, 3),
                "action": a_label,
                "action_conf": round(a_conf, 3),
                "face_ok": bool(face_ok),
            }
            if quality is not None:
                payload["quality"] = round(float(quality), 3)
            if send_overlay is not None:
                payload["overlay"] = send_overlay

            if ws.client_state == WebSocketState.CONNECTED:
                await ws.send_json(payload)

            await asyncio.sleep(0)

    except WebSocketDisconnect:
        pass
    except Exception as e:
        print("ws_frames error:", repr(e))
    finally:
        return

# ================== WebSocket: Keys =================
@app.websocket("/ws/keys")
async def ws_keys(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            ev = await ws.receive()
            if "text" in ev and ev["text"] is not None:
                txt = ev["text"]
                if txt.strip() == '{"type":"bye"}' or txt.strip().lower() == "bye":
                    break
                keys_times.append(time.monotonic())
            elif "bytes" in ev and ev["bytes"] is not None:
                keys_times.append(time.monotonic())
    except WebSocketDisconnect:
        pass
    except Exception as e:
        print("ws_keys error:", repr(e))
    finally:
        return
