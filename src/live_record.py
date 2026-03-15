import os
import sys
import time
import numpy as np
import sounddevice as sd
import soundfile as sf
import warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DEFAULT_DURATION  = 5        
DEFAULT_SR        = 22050    
DEFAULT_CHANNELS  = 1        
DEFAULT_OUTPUT    = "live_audio.wav"
SILENCE_THRESHOLD = 0.01     


def record_audio(
    filename  = DEFAULT_OUTPUT,
    duration  = DEFAULT_DURATION,
    sr        = DEFAULT_SR,
    countdown = True
):
    if countdown:
        print("\n🎙️  Get ready to speak...")
        for i in range(3, 0, -1):
            print(f"   {i}...", end=" ", flush=True)
            time.sleep(1)
        print()

    print(f"🔴 Recording for {duration} seconds... speak now!")

    try:
        recording = sd.rec(
            int(duration * sr),
            samplerate = sr,
            channels   = DEFAULT_CHANNELS,
            dtype      = "float32"
        )
        sd.wait()
    except Exception as e:
        print(f"❌ Recording failed: {e}")
        print("   Check your microphone is connected and not in use.")
        return None

    audio = recording.flatten()

    rms = np.sqrt(np.mean(audio ** 2))
    if rms < SILENCE_THRESHOLD:
        print("⚠️  Warning: Recording is very silent — is your mic working?")
        print(f"   RMS level: {rms:.5f}  (threshold: {SILENCE_THRESHOLD})")

    try:
        sf.write(filename, audio, sr)
        print(f"✅ Saved → {filename}  ({duration}s @ {sr}Hz, RMS={rms:.4f})")
    except Exception as e:
        print(f"❌ Could not save file: {e}")
        return None

    return filename


def record_and_predict(
    filename          = DEFAULT_OUTPUT,
    duration          = DEFAULT_DURATION,
    caller_number     = None,
    transcript_text   = None,
    use_risk_engine   = True
):

    from predict     import predict_voice, load_model
    from risk_engine import RiskEngine

    saved_file = record_audio(filename=filename, duration=duration)
    if saved_file is None:
        return None

    print("\n🔍 Analyzing voice...")
    model  = load_model()
    result = predict_voice(saved_file, model)

    if result is None:
        return None

    if use_risk_engine:
        engine     = RiskEngine()
        assessment = engine.assess(
            prediction_result = result,
            call_duration_sec = duration,
            caller_number     = caller_number,
            transcript_text   = transcript_text
        )
        engine.print_report(assessment)
        return assessment

    return result

def monitor_live(
    clip_duration = DEFAULT_DURATION,
    max_clips     = 10,
    caller_number = None
):
    
    from predict     import predict_voice, load_model
    from risk_engine import RiskEngine

    print("\n" + "=" * 50)
    print("  AEGIS AI — Live Call Monitor")
    print(f"  Analyzing {clip_duration}s clips  |  max {max_clips} clips")
    print("  Press Ctrl+C to stop")
    print("=" * 50)

    model  = load_model()
    engine = RiskEngine()   # single instance tracks repeat patterns

    ai_count    = 0
    human_count = 0

    try:
        for clip_num in range(1, max_clips + 1):
            print(f"\n─── Clip {clip_num}/{max_clips} ───────────────────────────")

            fname  = f"live_clip_{clip_num:02d}.wav"
            saved  = record_audio(filename=fname, duration=clip_duration, countdown=False)

            if saved is None:
                continue

            result = predict_voice(saved, model)
            if result is None:
                continue

            assessment = engine.assess(
                prediction_result = result,
                call_duration_sec = clip_duration,
                caller_number     = caller_number
            )

            tier = assessment["risk_tier"]

            # ── Inline summary (compact — full report via print_report) ───────
            label = result["label"]
            ai_p  = result["ai_prob"] * 100
            print(f"  → {label}  |  AI: {ai_p:.1f}%  |  Risk: {tier}")

            if result["prediction"] == 0:
                ai_count += 1
            else:
                human_count += 1

            # ── Auto-escalate on CRITICAL ─────────────────────────────────────
            if tier == "CRITICAL":
                print("\n🚨 CRITICAL RISK DETECTED — stopping monitor.")
                engine.print_report(assessment)
                break

    except KeyboardInterrupt:
        print("\n\n⏹  Monitor stopped by user.")

    # ── Session summary ───────────────────────────────────────────────────────
    total = ai_count + human_count
    print("\n" + "=" * 50)
    print("  📊 Session Summary")
    print(f"  Clips analyzed : {total}")
    print(f"  AI detected    : {ai_count}")
    print(f"  Human detected : {human_count}")
    if total > 0:
        ai_pct = ai_count / total * 100
        print(f"  AI rate        : {ai_pct:.0f}%")
        if ai_pct >= 60:
            print("  🚨 HIGH AI RATE — likely scam call")
        elif ai_pct >= 30:
            print("  ⚠️  MIXED — monitor closely")
        else:
            print("  ✅ Mostly human voice detected")
    print("=" * 50)


if __name__ == "__main__":
    print("=" * 50)
    print("  AEGIS AI — Live Voice Recorder")
    print("=" * 50)
    print("\nChoose mode:")
    print("  1 — Single recording + prediction")
    print("  2 — Continuous call monitor")

    choice = input("\nEnter 1 or 2: ").strip()

    if choice == "1":
        record_and_predict(
            filename      = "live_audio.wav",
            duration      = 5,
            caller_number = None,    # e.g. "+91-9876543210"
        )

    elif choice == "2":
        monitor_live(
            clip_duration = 5,
            max_clips     = 10,
            caller_number = None,
        )

    else:
        print("Invalid choice — running single recording.")
        record_and_predict(filename="live_audio.wav", duration=5)