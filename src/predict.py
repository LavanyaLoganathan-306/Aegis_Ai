import os
import joblib
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from preprocess import load_and_clean, TARGET_SR
from feature_extraction import extract_features, EXPECTED_FEATURE_LENGTH


MODEL_PATH = "../models/voice_model.pkl"   
HIGH_CONFIDENCE   = 0.80   # >= 80% → very sure
MEDIUM_CONFIDENCE = 0.60   # 60–80% → fairly sure
                           # < 60%  → uncertain


def load_model(model_path=MODEL_PATH):
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f" Model not found at: {model_path}\n"
            "   Run preprocess.py then train.py first."
        )
    model = joblib.load(model_path)
    print(f" Model loaded from {model_path}")
    return model


def predict_voice(file_path, model):
    
    if not os.path.exists(file_path):
        print(f" File not found: {file_path}")
        return None

    print(f"\n Analyzing: {os.path.basename(file_path)}")
    print("─" * 44)

    audio = load_and_clean(file_path)
    if audio is None:
        print(" Could not process audio (too short or silent).")
        return None

    features = extract_features(audio, sr=TARGET_SR)  

    
    if np.any(np.isnan(features)) or np.any(np.isinf(features)):
        print(" Feature extraction produced invalid values.")
        return None

    prediction = model.predict(features)[0]
    proba      = model.predict_proba(features)[0]  

    ai_prob    = proba[0]
    human_prob = proba[1]
    confidence_score = max(ai_prob, human_prob)

    
    if confidence_score >= HIGH_CONFIDENCE:
        confidence = "HIGH"
    elif confidence_score >= MEDIUM_CONFIDENCE:
        confidence = "MEDIUM"
    else:
        confidence = "UNCERTAIN"

    if prediction == 0:                          
        if confidence == "HIGH":
            risk_level = "HIGH"
        elif confidence == "MEDIUM":
            risk_level = "MEDIUM"
        else:
            risk_level = "MEDIUM"               
    else:                                        
        if confidence == "HIGH":
            risk_level = "LOW"
        else:
            risk_level = "LOW-MEDIUM"           

    label = "AI Voice" if prediction == 0 else "Human Voice"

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
    files = [
        os.path.join(folder_path, f)
        for f in sorted(os.listdir(folder_path))
        if f.lower().endswith(SUPPORTED)
    ]

    if not files:
        print(f"No audio files found in {folder_path}")
        return

    print(f"\n📂 Batch predicting {len(files)} files from: {folder_path}")
    results = [predict_voice(f, model) for f in files]
    results = [r for r in results if r is not None]

    ai_count    = sum(1 for r in results if r["prediction"] == 0)
    human_count = sum(1 for r in results if r["prediction"] == 1)

    print(f"\n Batch Summary: {ai_count} AI  |  {human_count} Human  |  {len(results)} total")
    return results



if __name__ == "__main__":
    model = load_model()
    predict_folder("../data/Ai_voice", model)
    predict_folder("../data/human_voice", model)
