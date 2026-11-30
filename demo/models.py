"""Model wrappers for the Neural Band demo.

Every model takes a mono float32 waveform at 22.05 kHz (any length), cuts it into
3 s windows, cleans each window the same way as src.preprocessing.audio.load_clip
(peak-normalize, pad to exactly 3 s), and returns per-window scores over the
11 IRMAS classes plus the average over windows.

Models:
  ast_zs   AST (AudioSet) zero-shot, AudioSet labels mapped to IRMAS classes.
           Always available; weights download from Hugging Face on first use (~350 MB).
  panns_zs PANNs CNN14 zero-shot. Needs `pip install panns-inference`; weights
           (~330 MB) download from Zenodo on first use.
  cnn      The project's SmallCNN on log-mels. Available when a checkpoint written by
           `python -m src.cnn.train_cnn` exists under checkpoints/cnn/*.pt
           (or set NEURAL_BAND_CNN=/path/to/file.pt).
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

import librosa
import numpy as np
import torch

from src.config import CLASS_CODES, CLASSES, CLIP_SECONDS, N_MELS, ROOT, SAMPLE_RATE
from src.preprocessing.audio import mel_spectrogram

try:  # the project's own AudioSet -> IRMAS table
    from src.foundation.zero_shot.run_zero_shot import AUDIOSET_MAP
except Exception:  # pragma: no cover - same table, in case optional deps are missing
    AUDIOSET_MAP = {
        "cel": ["Cello", "Double bass"], "cla": ["Clarinet"], "flu": ["Flute"],
        "gac": ["Acoustic guitar", "Strum"], "gel": ["Electric guitar"],
        "org": ["Organ", "Electronic organ", "Hammond organ"], "pia": ["Piano", "Electric piano"],
        "sax": ["Saxophone"], "tru": ["Trumpet"], "vio": ["Violin, fiddle", "Pizzicato"],
        "voi": ["Singing", "Male singing", "Female singing", "Choir"],
    }

AST_CHECKPOINT = os.environ.get("NEURAL_BAND_AST", "MIT/ast-finetuned-audioset-10-10-0.4593")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WIN = int(SAMPLE_RATE * CLIP_SECONDS)


# --------------------------------------------------------------------------- audio

def clean_window(y: np.ndarray) -> np.ndarray:
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 0:
        y = y / peak
    if len(y) < WIN:
        y = np.pad(y, (0, WIN - len(y)))
    return y[:WIN].astype(np.float32)


def windows(y: np.ndarray, hop_s: float = 1.5, max_windows: int = 40):
    """3 s windows every `hop_s` seconds. Returns (starts_s, (N, WIN) array)."""
    hop = int(SAMPLE_RATE * hop_s)
    if len(y) <= WIN:
        starts = [0]
    else:
        starts = list(range(0, len(y) - WIN + 1, hop))
        if starts[-1] + WIN < len(y):           # cover the tail
            starts.append(len(y) - WIN)
    starts = starts[:max_windows]
    return [s / SAMPLE_RATE for s in starts], np.stack([clean_window(y[s:s + WIN]) for s in starts])


def audioset_to_irmas(probs: np.ndarray, labels: list[str]) -> np.ndarray:
    index = {n.lower(): i for i, n in enumerate(labels)}
    out = np.zeros((len(probs), len(CLASS_CODES)), dtype=np.float32)
    for c, code in enumerate(CLASS_CODES):
        cols = [index[n.lower()] for n in AUDIOSET_MAP[code] if n.lower() in index]
        if cols:
            out[:, c] = probs[:, cols].max(axis=1)
    return out


def top_labels(probs: np.ndarray, labels: list[str], k: int = 8):
    mean = probs.mean(axis=0)
    idx = np.argsort(-mean)[:k]
    return [{"label": labels[i], "score": float(mean[i])} for i in idx]


# --------------------------------------------------------------------------- models

class Model:
    key = ""
    name = ""
    description = ""
    score_kind = "probability"  # or "audioset score"

    def available(self) -> tuple[bool, str]:
        return True, ""

    def predict(self, wins: np.ndarray) -> dict:
        raise NotImplementedError


class ASTZeroShot(Model):
    key, name = "ast_zs", "AST zero-shot"
    description = ("Audio Spectrogram Transformer trained on AudioSet, no IRMAS training. "
                   "Class score = max AudioSet probability over the mapped labels.")
    score_kind = "AudioSet score"

    def __init__(self):
        self._lock = threading.Lock()
        self._fe = self._net = None

    def _load(self):
        with self._lock:
            if self._net is None:
                from transformers import ASTFeatureExtractor, ASTForAudioClassification
                self._fe = ASTFeatureExtractor.from_pretrained(AST_CHECKPOINT)
                self._net = ASTForAudioClassification.from_pretrained(AST_CHECKPOINT).eval().to(DEVICE)
                cfg = self._net.config
                self.labels = [cfg.id2label[i] for i in range(cfg.num_labels)]

    @torch.no_grad()
    def predict(self, wins):
        self._load()
        w16 = librosa.resample(wins, orig_sr=SAMPLE_RATE, target_sr=16000, axis=-1)
        x = self._fe(list(w16), sampling_rate=16000, return_tensors="pt")["input_values"].to(DEVICE)
        probs = torch.sigmoid(self._net(input_values=x).logits).cpu().numpy()
        return {"scores": audioset_to_irmas(probs, self.labels), "audioset_top": top_labels(probs, self.labels)}


class PANNsZeroShot(Model):
    key, name = "panns_zs", "PANNs zero-shot"
    description = ("PANNs CNN14 trained on AudioSet, no IRMAS training. "
                   "Class score = max AudioSet probability over the mapped labels.")
    score_kind = "AudioSet score"

    def __init__(self):
        self._lock = threading.Lock()
        self._net = None

    def available(self):
        try:
            import panns_inference  # noqa: F401
            return True, ""
        except Exception:
            return False, "pip install panns-inference"

    def _load(self):
        with self._lock:
            if self._net is None:
                from panns_inference import AudioTagging, labels
                _load = torch.load  # official checkpoint is a full pickle (trusted, Zenodo)
                torch.load = lambda *a, **k: _load(*a, **{"weights_only": False, **k})
                try:
                    self._net = AudioTagging(checkpoint_path=None, device="cpu").model.eval().to(DEVICE)
                finally:
                    torch.load = _load
                self.labels = list(labels)

    @torch.no_grad()
    def predict(self, wins):
        self._load()
        w32 = librosa.resample(wins, orig_sr=SAMPLE_RATE, target_sr=32000, axis=-1)
        probs = self._net(torch.as_tensor(w32, device=DEVICE), None)["clipwise_output"].cpu().numpy()
        return {"scores": audioset_to_irmas(probs, self.labels), "audioset_top": top_labels(probs, self.labels)}


def find_cnn_checkpoint() -> Path | None:
    env = os.environ.get("NEURAL_BAND_CNN")
    if env:
        return Path(env) if Path(env).exists() else None
    found = sorted((ROOT / "checkpoints" / "cnn").glob("*.pt"))
    # prefer the full-data run (…_p100_…) if there is one
    full = [p for p in found if "_p100_" in p.name]
    return (full or found or [None])[0]


class CNN(Model):
    key, name = "cnn", "CNN (trained on IRMAS)"
    description = "The project's SmallCNN on 128-bin log-mel spectrograms, trained on the IRMAS train split."

    def __init__(self):
        self._lock = threading.Lock()
        self._net = None
        self.ckpt = find_cnn_checkpoint()

    def available(self):
        if self.ckpt is None:
            return False, "no checkpoints/cnn/*.pt — run python -m src.cnn.train_cnn --subsets 100 --seeds 0"
        return True, self.ckpt.name

    def _load(self):
        with self._lock:
            if self._net is None:
                from src.cnn.train_cnn import SmallCNN
                ck = torch.load(self.ckpt, map_location="cpu", weights_only=False)
                self.classes = list(ck.get("classes", CLASS_CODES))
                net = SmallCNN(len(self.classes))
                net.load_state_dict(ck["state_dict"])
                self._net = net.eval().to(DEVICE)
                self.mean = torch.as_tensor(ck["mean"]).float().to(DEVICE)
                self.std = torch.as_tensor(ck["std"]).float().to(DEVICE)
                self.win = int(ck.get("win", 130))

    @torch.no_grad()
    def predict(self, wins):
        from src.cnn.train_cnn import eval_starts
        self._load()
        mels = np.stack([mel_spectrogram(w, n_mels=N_MELS) for w in wins])[:, None]
        x = (torch.as_tensor(mels, device=DEVICE) - self.mean) / self.std
        starts = eval_starts(x.shape[-1], self.win)
        p = sum(torch.softmax(self._net(x[..., s:s + self.win]), 1) for s in starts) / len(starts)
        p = p.cpu().numpy()
        order = [self.classes.index(c) for c in CLASS_CODES]
        return {"scores": p[:, order]}


MODELS: dict[str, Model] = {m.key: m for m in (ASTZeroShot(), PANNsZeroShot(), CNN())}


def run(model_key: str, y: np.ndarray, hop_s: float = 1.5) -> dict:
    model = MODELS[model_key]
    ok, why = model.available()
    if not ok:
        raise RuntimeError(f"{model.name} is not available: {why}")
    y, _ = librosa.effects.trim(y, top_db=40)   # same silence trim as load_clip
    starts, wins = windows(y, hop_s=hop_s)
    out = model.predict(wins)
    scores = out["scores"]
    mean = scores.mean(axis=0)
    ranked = np.argsort(-mean)
    return {
        "model": model.key,
        "model_name": model.name,
        "score_kind": model.score_kind,
        "classes": [{"code": c, "name": CLASSES[c]} for c in CLASS_CODES],
        "mean": mean.round(4).tolist(),
        "top": [{"code": CLASS_CODES[i], "name": CLASSES[CLASS_CODES[i]], "score": float(mean[i])}
                for i in ranked[:3]],
        "windows": [{"start": round(s, 2), "scores": row.round(4).tolist(),
                     "pred": CLASS_CODES[int(row.argmax())]} for s, row in zip(starts, scores)],
        "audioset_top": out.get("audioset_top"),
    }


def spectrogram_preview(y: np.ndarray, max_frames: int = 600) -> dict:
    """Log-mel of the (trimmed) input, scaled to 0..255 for drawing on a canvas."""
    y, _ = librosa.effects.trim(y, top_db=40)
    y = y[: SAMPLE_RATE * 60]
    m =mel_spectrogram(y.astype(np.float32), n_mels=96)
    if m.shape[1] > max_frames:
        idx = np.linspace(0, m.shape[1] - 1, max_frames).astype(int)
        m = m[:, idx]
    lo, hi = float(m.min()), float(m.max())
    img = ((m - lo) / max(hi - lo, 1e-6) * 255).astype(np.uint8)
    return {"rows": img.shape[0], "cols": img.shape[1], "data": img[::-1].flatten().tolist(),
            "seconds": round(len(y) / SAMPLE_RATE, 2)}
