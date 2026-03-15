import os
import sys
import numpy as np
import warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from preprocess import load_and_clean, TARGET_SR
from feature_extraction import extract_features, EXPECTED_FEATURE_LENGTH

DATA_PATHS = {
    "human" : "data/human_voice",   # label 1
    "ai"    : "data/Ai_voice",      # label 0
}

LABELS = {
    "human" : 1,
    "ai"    : 0,
}

OUTPUT_X         = "data/X.npy"
OUTPUT_Y         = "data/y.npy"
SUPPORTED_EXT    = (".wav", ".mp3", ".flac", ".ogg", ".m4a")
MIN_SAMPLES_WARN = 20   # warn if fewer than this per class

def build_dataset():
    print("=" * 56)
    print("  AEGIS AI — Dataset Builder")
    print(f"  Feature vector : {EXPECTED_FEATURE_LENGTH} dimensions")
    print(f"  Sample rate    : {TARGET_SR} Hz")
    print("=" * 56)

    X, y = [], []
    stats = {}   # per-class counts

    for category, folder in DATA_PATHS.items():
        label = LABELS[category]
        print(f"\n📁 [{category.upper()}]  label={label}  →  {folder}")

        
        if not os.path.exists(folder):
            print(f"   ❌ Folder not found: {folder}")
            print(f"      Create it and add audio files, then re-run.\n")
            stats[category] = {"found": 0, "ok": 0, "skipped": 0}
            continue

        files = [
            f for f in sorted(os.listdir(folder))
            if f.lower().endswith(SUPPORTED_EXT)
        ]

        if not files:
            print(f"   ⚠️  No audio files found in {folder}")
            stats[category] = {"found": 0, "ok": 0, "skipped": 0}
            continue

        ok_count      = 0
        skipped_count = 0

        for i, fname in enumerate(files):
            fpath = os.path.join(folder, fname)
            print(f"   [{i+1:02d}/{len(files)}] {fname}", end=" ... ")

            
            audio = load_and_clean(fpath)
            if audio is None:
                print("⏭  skipped (silent/short)")
                skipped_count += 1
                continue

            try:
                features = extract_features(audio, sr=TARGET_SR).flatten()
            except Exception as e:
                print(f"❌ feature error: {e}")
                skipped_count += 1
                continue

            
            if features.shape[0] != EXPECTED_FEATURE_LENGTH:
                print(f"❌ wrong shape {features.shape[0]} ≠ {EXPECTED_FEATURE_LENGTH}")
                skipped_count += 1
                continue

            if np.any(np.isnan(features)) or np.any(np.isinf(features)):
                print("❌ NaN/Inf detected — skipped")
                skipped_count += 1
                continue

            X.append(features)
            y.append(label)
            ok_count += 1
            print(f"✅ ({features.shape[0]} features)")

        stats[category] = {
            "found"  : len(files),
            "ok"     : ok_count,
            "skipped": skipped_count
        }

        
        if ok_count < MIN_SAMPLES_WARN:
            print(f"\n   ⚠️  Only {ok_count} usable samples for [{category}].")
            print(f"      Add more audio files for better accuracy (aim for 50+).")

    
    if len(X) == 0:
        print("\n❌ No features extracted. Check your data folders.\n")
        return

    y_arr    = np.array(y, dtype=np.int32)
    n_ai     = np.sum(y_arr == 0)
    n_human  = np.sum(y_arr == 1)

    if n_ai == 0 or n_human == 0:
        print("\n❌ Need samples from BOTH classes (AI + Human) to build dataset.\n")
        return

    
    X_arr = np.array(X, dtype=np.float32)
    idx   = np.random.RandomState(42).permutation(len(X_arr))
    X_arr = X_arr[idx]
    y_arr = y_arr[idx]

    
    os.makedirs("data", exist_ok=True)
    np.save(OUTPUT_X, X_arr)
    np.save(OUTPUT_Y, y_arr)

    print("\n" + "=" * 56)
    print("  ✅ Dataset built successfully!")
    print(f"  X shape    : {X_arr.shape}   (samples × features)")
    print(f"  y shape    : {y_arr.shape}")
    print()
    for category, s in stats.items():
        print(f"  [{category:<6}]  found={s['found']}  "
              f"used={s['ok']}  skipped={s['skipped']}")
    print()
    print(f"  AI samples    : {n_ai}")
    print(f"  Human samples : {n_human}")

    # Balance warning
    if abs(n_ai - n_human) > 5:
        print(f"\n  ⚠️  Class imbalance detected ({n_ai} AI vs {n_human} Human).")
        print(f"     train.py handles this with class_weight='balanced'.")
        print(f"     Still, try to match counts for best accuracy.")

    print(f"\n  Saved → {OUTPUT_X}")
    print(f"  Saved → {OUTPUT_Y}")
    print("\n  ▶  Now run:  python src/train.py")
    print("=" * 56)


if __name__ == "__main__":
    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    build_dataset()