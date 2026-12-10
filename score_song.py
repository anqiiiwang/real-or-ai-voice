"""
Score a real song (e.g. downloaded from Bilibili) with our detectors, the way it would work in practice:

  1. cut an excerpt of the song (what the audience hears)
  2. separate the vocals with Demucs (htdemucs)
  3. score the separated vocals with the two WavLM detectors, per 4 s window, averaged:
       - trained on clean audio only
       - trained with edited clips added (augmentation)
     Both are trained on ALL 11 CtrSVDD singers (the song is new data anyway).

Writes the audio to docs/live/ and the result to docs/data/live.js, which pre.html reads.
The song excerpts are NOT pushed to GitHub (docs/live/ is in .gitignore): play pre.html from your laptop.

Install once:   pip install demucs
Run (after rotate.py and aug.py for WavLM-Large, so the training features are cached):
    python score_song.py --song "song.mp3" --label ai    --title "AI cover of ..."    --start 45
    python score_song.py --song "song2.mp3" --label human --title "Original by ..."   --start 60
  --label is the truth (you know it from the source), --start is where the excerpt begins (seconds).
  Running again with the same --title replaces that entry. --clear removes all entries.
  For a voice-only clip (a cappella, no music) add --dry: it is scored directly, without separation.
  For a song with music that should be played as voice only, add --vocals-only: Demucs removes the music,
  and the audience hears the separated vocals (e.g. an AI cover with its accompaniment removed).
"""
import argparse
import csv
import json
import random
import re
from collections import Counter
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from sklearn.model_selection import GroupKFold, cross_val_predict

import baseline as B
from aug import DEFAULT_TRAIN_EDITS
from rotate import add_common_args, build_pool_and_folds


def separate_vocals(mix, sr, device, model=None):
    """mix: (channels, samples) at sr. Returns vocals (samples,) mono at sr."""
    if model is None:
        from demucs.pretrained import get_model
        model = get_model("htdemucs")
    from demucs.apply import apply_model
    model.eval()
    x = librosa.resample(mix, orig_sr=sr, target_sr=model.samplerate) if sr != model.samplerate else mix
    if x.shape[0] == 1:
        x = np.repeat(x, 2, axis=0)
    wav = torch.tensor(x[:2], dtype=torch.float32)
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    wav = (wav - mean) / std
    with torch.no_grad():
        try:
            out = apply_model(model, wav[None], device=device, split=True, overlap=0.25, progress=True)[0]
        except Exception:  # some ops are not supported on MPS: fall back to CPU
            out = apply_model(model, wav[None], device="cpu", split=True, overlap=0.25, progress=True)[0]
    vocals = (out[model.sources.index("vocals")] * std + mean).mean(0).numpy()
    return librosa.resample(vocals, orig_sr=model.samplerate, target_sr=sr) if sr != model.samplerate else vocals


def main():
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    ap.set_defaults(model="microsoft/wavlm-large")
    ap.add_argument("--song", help="audio file of the song (mp3, wav, flac, ...)")
    ap.add_argument("--label", choices=["ai", "human"], help="the truth: AI-sung or human-sung")
    ap.add_argument("--title", help="short title shown on the slide")
    ap.add_argument("--start", type=float, default=30.0, help="excerpt start in seconds")
    ap.add_argument("--length", type=float, default=15.0, help="excerpt length in seconds")
    ap.add_argument("--train-edits", default=DEFAULT_TRAIN_EDITS)
    ap.add_argument("--site", default="docs")
    ap.add_argument("--clear", action="store_true", help="remove all songs from live.js")
    ap.add_argument("--dry", action="store_true",
                    help="the clip is already voice only (a cappella): skip Demucs separation")
    ap.add_argument("--vocals-only", action="store_true",
                    help="song with music, but the audience hears only the separated vocals (a 'voice only' round)")
    args = ap.parse_args()

    dest = Path(args.site) / "data" / "live.js"
    entries = []
    if dest.exists() and not args.clear:
        txt = dest.read_text()
        entries = json.loads(txt[txt.index("["): txt.rindex("]") + 1])
    if args.clear:
        dest.write_text("window.LIVE = [];\n")
        print("cleared", dest)
        return
    if not (args.song and args.label and args.title):
        raise SystemExit("give --song, --label and --title")

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    tag = args.model.split("/")[-1]
    slug = re.sub(r"[^a-z0-9]+", "_", args.title.lower()).strip("_")[:40] or "song"
    live = Path(args.site) / "live"
    live.mkdir(parents=True, exist_ok=True)

    # 1. excerpt (what the audience hears), at the song's own quality
    mix, sr = librosa.load(args.song, sr=None, mono=False, offset=args.start, duration=args.length)
    mix = np.atleast_2d(mix)
    mix_file = live / f"{slug}_mix.wav"
    sf.write(mix_file, mix.T, sr)
    print(f"excerpt: {mix.shape[1] / sr:.1f} s at {sr} Hz -> {mix_file}")

    # 2. separate the vocals (not needed for a cappella clips)
    if args.dry:
        print("voice-only clip: no separation")
        vocals = mix.mean(0)
    else:
        print("separating vocals with Demucs (first run downloads the model, ~80 MB)...")
        vocals = separate_vocals(mix, sr, "cpu" if device == "mps" else device)
    voc16 = librosa.resample(vocals, orig_sr=sr, target_sr=16000)
    voc_file = live / f"{slug}_vocals.wav"
    sf.write(voc_file, voc16 / (np.max(np.abs(voc16)) + 1e-9) * 0.9, 16000)
    print(f"vocals -> {voc_file}")

    # 3. detectors trained on all singers
    rng = random.Random(args.seed)
    files, pool, singers, folds = build_pool_and_folds(args, rng)
    y = np.array([r["label"] == "deepfake" for r in pool], int)
    groups = np.array([r["singer"] for r in pool])
    ext = B.Extractor(args.model, device)
    train_edits = args.train_edits.split(",")
    X = {e: B.extract(pool, files, ext, e, args, B.cache_path(out, tag, "pool", e, pool, args))
         for e in ["clean"] + train_edits}

    f = out / f"{tag}_rotate_folds.csv"
    if f.exists():  # the layer picked most often in the singer folds
        L = Counter(int(r["layer"]) for r in csv.DictReader(open(f))).most_common(1)[0][0]
    else:
        L = 7
    cv = GroupKFold(n_splits=5)

    def fit(edits):
        Xtr = np.concatenate([X[e][:, L] for e in ["clean"] + edits])
        ytr = np.concatenate([y] * (1 + len(edits)))
        gtr = np.concatenate([groups] * (1 + len(edits)))
        oof = cross_val_predict(B.clf(), Xtr, ytr, groups=gtr, cv=cv, method="predict_proba")[:, 1]
        _, thr = B.eer(ytr, oof, return_threshold=True)
        return B.clf().fit(Xtr, ytr), float(thr)

    print(f"training detectors on all {len(singers)} singers (layer {L})...")
    m_none, thr_none = fit([])
    m_aug, thr_aug = fit(train_edits)

    W = int(ext.sr * args.seconds)
    v = librosa.resample(voc16, orig_sr=16000, target_sr=ext.sr) if ext.sr != 16000 else voc16
    starts = list(range(0, len(v) - W + 1, W)) or [0]
    feat = ext([B.fix_length(v[s:s + W], ext.sr, args.seconds) for s in starts])[:, L]
    s_none = float(m_none.predict_proba(feat)[:, 1].mean())
    s_aug = float(m_aug.predict_proba(feat)[:, 1].mean())

    say = lambda s, t: "AI" if s > t else "Human"
    print(f"\n{args.title}  (truth: {args.label.upper()})")
    print(f"  trained on clean : {say(s_none, thr_none):5s}  score {s_none:.2f}  threshold {thr_none:.2f}")
    print(f"  trained with edits: {say(s_aug, thr_aug):5s}  score {s_aug:.2f}  threshold {thr_aug:.2f}")

    voice_only = args.dry or args.vocals_only
    entry = {"title": args.title, "ai": args.label == "ai", "dry": voice_only,
             "mix": f"live/{(voc_file if args.vocals_only else mix_file).name}", "vocals": f"live/{voc_file.name}",
             "score_none": round(s_none, 3), "thr_none": round(thr_none, 3),
             "score_aug": round(s_aug, 3), "thr_aug": round(thr_aug, 3)}
    entries = [e for e in entries if e["title"] != args.title] + [entry]
    dest.write_text("// generated by score_song.py\nwindow.LIVE = " + json.dumps(entries, indent=1) + ";\n")
    print(f"\nwrote {dest} ({len(entries)} song(s))")


if __name__ == "__main__":
    main()
