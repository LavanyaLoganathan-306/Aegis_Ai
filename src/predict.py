import os
import joblib
import numpy as np
import warnings
warnings.filterwarnings("ignore")

# ✅ FIX 1: Absolute paths — works from any directory
BASE_DIR   = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
MODEL_PATH = os.path.join(BASE_DIR, "models", "voice_model.pkl")

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from preprocess import load_and_clean, TARGET_SR
from feature_extraction import extract_features, EXPECTED_FEATURE_LENGTH


HIGH_CONFIDENCE   = 0.80   # >= 80% → very sure
MEDIUM_CONFIDENCE = 0.60   # 60–80% → fairly sure
                           # < 60%  → uncertain


def load_model(model_path=MODEL_PATH):
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"❌ Model not found at: {model_path}\n"
            "   Run dataset_builder.py then train.py first."
        )
    model = joblib.load(model_path)
    print(f"✅ Model loaded from {model_path}")
    return model


def predict_voice(file_path, model):
    if not os.path.exists(file_path):
        print(f"❌ File not found: {file_path}")
        return None

    print(f"\n🎙️  Analyzing: {os.path.basename(file_path)}")
    print("─" * 44)

    # Step 1: Load audio
    audio = load_and_clean(file_path)
    if audio is None:
        print("⚠️  Could not process audio (too short or silent).")
        return None

    # Step 2: Extract features
    features = extract_features(audio, sr=TARGET_SR)

    # ✅ FIX 2: Flatten and reshape to (1, n_features) for model input
    features = features.flatten().reshape(1, -1)

    # Validate feature length
    if features.shape[1] != EXPECTED_FEATURE_LENGTH:
        print(f"❌ Feature shape mismatch: got {features.shape[1]}, expected {EXPECTED_FEATURE_LENGTH}")
        return None

    # Validate no NaN/Inf
    if np.any(np.isnan(features)) or np.any(np.isinf(features)):
        print("❌ Feature extraction produced invalid values (NaN/Inf).")
        return None

    # Step 3: Predict
    # ✅ Pipeline handles scaling internally — no manual scaler.pkl needed
    prediction = model.predict(features)[0]
    proba      = model.predict_proba(features)[0]

    ai_prob    = proba[0]
    human_prob = proba[1]
    confidence_score = max(ai_prob, human_prob)

    # Confidence tier
    if confidence_score >= HIGH_CONFIDENCE:
        confidence = "HIGH"
    elif confidence_score >= MEDIUM_CONFIDENCE:
        confidence = "MEDIUM"
    else:
        confidence = "UNCERTAIN"

    # Risk level
    if prediction == 0:          # AI voice detected
        if confidence == "HIGH":
            risk_level = "HIGH"
        elif confidence == "MEDIUM":
            risk_level = "MEDIUM"
        else:
            risk_level = "MEDIUM"
    else:                        # Human voice detected
        if confidence == "HIGH":
            risk_level = "LOW"
        else:
            risk_level = "LOW-MEDIUM"

    label = "🤖 AI Voice" if prediction == 0 else "🧑 Human Voice"

    print(f"  Prediction  : {label}")
    print(f"  AI Prob     : {ai_prob*100:.1f}%")
    print(f"  Human Prob  : {human_prob*100:.1f}%")
    print(f"  Confidence  : {confidence}  ({confidence_score*100:.1f}%)")
    print(f"  Risk Level  : {risk_level}")
    print("─" * 44)

    return {
        "file"       : file_path,
        "label"      : label,
        "prediction" : int(prediction),
        "ai_prob"    : round(float(ai_prob), 4),
        "human_prob" : round(float(human_prob), 4),
        "confidence" : confidence,
        "risk_level" : risk_level
    }


def predict_folder(folder_path, model):
    SUPPORTED = (".wav", ".mp3", ".flac", ".ogg", ".m4a")

    if not os.path.exists(folder_path):
        print(f"❌ Folder not found: {folder_path}")
        return []

    files = [
        os.path.join(folder_path, f)
        for f in sorted(os.listdir(folder_path))
        if f.lower().endswith(SUPPORTED)
    ]

    if not files:
        print(f"⚠️  No audio files found in {folder_path}")
        return []

    print(f"\n📂 Batch predicting {len(files)} files from: {folder_path}")
    results = [predict_voice(f, model) for f in files]
    results = [r for r in results if r is not None]

    ai_count    = sum(1 for r in results if r["prediction"] == 0)
    human_count = sum(1 for r in results if r["prediction"] == 1)

    print(f"\n📊 Batch Summary → 🤖 AI: {ai_count}  |  🧑 Human: {human_count}  |  Total: {len(results)}")
    return results


if __name__ == "__main__":
    model = load_model()

    # ✅ FIX 3: Absolute paths for folders
    predict_folder(os.path.join(BASE_DIR, "data", "Ai_voice"),    model)
    predict_folder(os.path.join(BASE_DIR, "data", "human_voice"), model)