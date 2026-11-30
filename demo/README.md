# Neural Band demo app

A local web app: upload or record a clip, pick a model, and see which of the 11 IRMAS
instruments it hears. It shows per-class scores, a spectrogram with a prediction for each 3 s
window, the top AudioSet labels (zero-shot models), and the project's test-set results.

## Run it

From the **repo root**:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r demo/requirements.txt
python -m demo.app                   # → open http://localhost:8000
```

Or just `./demo/run.sh` (macOS/Linux) / `demo\run.bat` (Windows), which do the same.

The first prediction with **AST zero-shot** downloads its weights from Hugging Face
(~350 MB, once). Use `python -m demo.app --preload` to do that at startup instead, and
`--port 8080` to change the port.

## Models

| Model | Needs | Notes |
|---|---|---|
| AST zero-shot | nothing extra | `MIT/ast-finetuned-audioset-10-10-0.4593`, AudioSet labels mapped to IRMAS classes with `AUDIOSET_MAP` from `src/foundation/zero_shot/run_zero_shot.py` (test macro-F1 0.668) |
| PANNs zero-shot | `pip install panns-inference` | CNN14; weights download from Zenodo on first use (test macro-F1 0.689) |
| CNN (trained on IRMAS) | a checkpoint in `checkpoints/cnn/*.pt` | written by `python -m src.cnn.train_cnn --subsets 100 --seeds 0` (≈ test macro-F1 0.756). A `_p100_` checkpoint is preferred. Or point to any file with `NEURAL_BAND_CNN=/path/to/model.pt` |

Models that aren't set up are greyed out in the UI with the command to enable them.
If you trained the CNN on Colab, download `checkpoints/cnn/specaug1_clip3s_p100_s0.pt` from
Drive into the same folder locally. It becomes the default model once it's there.

## How a clip is processed

Same cleaning as `src/preprocessing/audio.py`: resample to 22.05 kHz mono, trim
silence (40 dB), then cut into 3 s windows with a 1.5 s hop (max 60 s of audio). Each
window is peak-normalized and padded to exactly 3 s, scored, and the scores are averaged.
The browser decodes the file (wav, mp3, m4a, ogg, webm…) and sends 22.05 kHz WAV, so
no ffmpeg is needed.

Zero-shot scores are AudioSet probabilities (max over the mapped labels), so they don't
sum to 1 across classes; the CNN gives softmax probabilities.

## Files

```
demo/
  app.py            FastAPI server (/, /api/models, /api/predict, /api/results)
  models.py         AST / PANNs / CNN wrappers, windowing, label mapping
  static/index.html the whole front end (no build step)
  requirements.txt
  run.sh, run.bat
```
