import sys
import os

# This tells Python where to find your src/ and models/
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import shutil
import uuid

from predict import predict_voice, load_model
from risk_engine import RiskEngine

# ── App setup ──────────────────────────────────────────
app = FastAPI(title="AEGIS AI — Voice Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Load model ONCE at startup (not per request) ────────
MODEL_PATH = os.path.join(ROOT, "models", "voice_model.pkl")
model       = load_model(MODEL_PATH)
risk_engine = RiskEngine()

# Temp folder to save uploaded audio
TEMP_DIR = os.path.join(ROOT, "api", "temp_audio")
os.makedirs(TEMP_DIR, exist_ok=True)


# ── Health check ────────────────────────────────────────
@app.get("/")
def root():
    return {"status": "AEGIS AI is running"}


# ── Main analysis endpoint ──────────────────────────────
@app.post("/analyze")
async def analyze(
    audio: UploadFile = File(...),
    caller_number: str = "",
    transcript:    str = "",
):
    # Only accept audio files
    allowed = ["audio/wav", "audio/wave", "audio/mpeg",
               "audio/flac", "audio/ogg", "application/octet-stream"]
    if audio.content_type not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {audio.content_type}"
        )

    # Save uploaded file to a temp path
    temp_filename = f"{uuid.uuid4()}.wav"
    temp_path     = os.path.join(TEMP_DIR, temp_filename)

    try:
        with open(temp_path, "wb") as f:
            shutil.copyfileobj(audio.file, f)

        # Run your existing ML engine
        result = predict_voice(temp_path, model)

        if result is None:
            raise HTTPException(
                status_code=422,
                detail="Could not process audio — too short or silent"
            )

        # Run risk engine on top
        assessment = risk_engine.assess(
            prediction_result = result,
            call_duration_sec = 3,
            caller_number     = caller_number or None,
            transcript_text   = transcript   or None,
        )

        # Build clean JSON response for Flutter
        return {
            "success":      True,
            "prediction":   result["prediction"],       # 0=AI, 1=Human
            "label":        result["label"],             # "AI Voice" / "Human Voice"
            "ai_prob":      result["ai_prob"],           # 0.0 - 1.0
            "human_prob":   result["human_prob"],        # 0.0 - 1.0
            "confidence":   result["confidence"],        # HIGH / MEDIUM / UNCERTAIN
            "risk_level":   result["risk_level"],        # HIGH / MEDIUM / LOW
            "risk_score":   assessment["total_score"],   # 0-100
            "risk_tier":    assessment["risk_tier"],
            "actions":      assessment.get("recommended_actions", []),
        }

    finally:
        # Always clean up the temp file
        if os.path.exists(temp_path):
            os.remove(temp_path)


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)