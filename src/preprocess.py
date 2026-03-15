import os
import numpy as np
import librosa
import warnings
warnings.filterwarnings("ignore")

from feature_extraction import extract_features, EXPECTED_FEATURE_LENGTH

AI_VOICE_DIR    = "../data/Ai_voice"
HUMAN_VOICE_DIR = "../data/human_voice"    
OUTPUT_X        = "../data/X.npy"
OUTPUT_Y        = "../data/y.npy"

TARGET_SR       = 22050
DURATION        = 5                     
SAMPLES         = TARGET_SR * DURATION  

SUPPORTED_EXT   = (".wav", ".mp3", ".flac", ".ogg", ".m4a")

LABEL_AI    = 0
LABEL_HUMAN = 1

def load_and_clean(file_path):
    try:
        audio, sr = librosa.load(file_path, sr=TARGET_SR, mono=True)
    except Exception as e:
        print(f"      ⚠️  Could not load {file_path}: {e}")
        return None

    audio, _ = librosa.effects.trim(audio, top_db=20)

    
    if len(audio) < TARGET_SR * 0.5:  
        print(f"      ⚠️  Skipping (too short/silent): {file_path}")
        return None

    if len(audio) >= SAMPLES:
        audio = audio[:SAMPLES]
    else:
        audio = np.pad(audio, (0, SAMPLES - len(audio)), mode="constant")


    max_val = np.max(np.abs(audio))
    if max_val > 1e-6:
        audio = audio / max_val

    return audio


def process_folder(folder_path, label, label_name):
    """
    Loops through all audio files in folder_path,
    extracts features from each, returns (X, y) arrays.
    """
    if not os.path.exists(folder_path):
        print(f"\n   ❌ Folder not found: {folder_path}")
        print(f"      Create it and add .wav files, then re-run.")
        return np.array([]), np.array([])

    files = [
        f for f in sorted(os.listdir(folder_path))
        if f.lower().endswith(SUPPORTED_EXT)
    ]

    if len(files) == 0:
        print(f"\n   ⚠️  No audio files found in: {folder_path}")
        return np.array([]), np.array([])

    print(f"\n   📁 {label_name} ({len(files)} files) → {folder_path}")

    X_list, y_list = [], []

    for i, fname in enumerate(files):
        fpath = os.path.join(folder_path, fname)
        print(f"      [{i+1:02d}/{len(files)}] {fname}", end=" ... ")

        audio = load_and_clean(fpath)
        if audio is None:
            print("skipped")
            continue

        features = extract_features(audio, sr=TARGET_SR)  
        features = features.flatten()                      

        
        if np.any(np.isnan(features)) or np.any(np.isinf(features)):
            print("⚠️  NaN/Inf in features — skipped")
            continue

        X_list.append(features)
        y_list.append(label)
        print(f"✅  features: {features.shape}")

    if len(X_list) == 0:
        return np.array([]), np.array([])

    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.int32)

def main():
    print("=" * 56)
    print("  AEGIS AI — Preprocessing & Feature Extraction")
    print("=" * 56)
    print(f"\n  Feature vector length : {EXPECTED_FEATURE_LENGTH}")
    print(f"  Audio duration        : {DURATION}s @ {TARGET_SR}Hz")

    X_ai, y_ai = process_folder(AI_VOICE_DIR, LABEL_AI, "AI Voice")

    X_human, y_human = process_folder(HUMAN_VOICE_DIR, LABEL_HUMAN, "Human Voice")

    if len(X_ai) == 0 or len(X_human) == 0:
        print("\n❌ Need audio files in BOTH folders to train.")
        print("   Add .wav files and re-run preprocess.py\n")
        return

    X = np.vstack([X_ai, X_human])
    y = np.concatenate([y_ai, y_human])

    indices = np.random.RandomState(42).permutation(len(X))
    X, y = X[indices], y[indices]

    os.makedirs("data", exist_ok=True)
    np.save(OUTPUT_X, X)
    np.save(OUTPUT_Y, y)
    
    print("\n" + "=" * 56)
    print("  ✅ Preprocessing complete!")
    print(f"  X shape  : {X.shape}   (samples × features)")
    print(f"  y shape  : {y.shape}")
    print(f"  AI voice : {np.sum(y == LABEL_AI)} samples")
    print(f"  Human    : {np.sum(y == LABEL_HUMAN)} samples")
    print(f"\n  Saved → {OUTPUT_X}")
    print(f"  Saved → {OUTPUT_Y}")
    print("\n  ▶  Now run:  python train.py")
    print("=" * 56)


if __name__ == "__main__":
    main()