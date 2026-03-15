

import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings("ignore")

COLORS = {
    "ai"      : "#FF4B4B",   
    "human"   : "#00C48C",   
    "bg"      : "#0E1117",   
    "panel"   : "#1A1D27",   
    "text"    : "#FAFAFA",
    "subtext" : "#8B8FA8",
    "accent"  : "#4B9EFF",
    "bar_ai"  : "#FF6B6B",
    "bar_hum" : "#51CF66",
}


def generate_full_report(audio_path, prediction_result=None):
    

    audio, sr = librosa.load(audio_path, sr=22050, mono=True)
    audio     = librosa.util.normalize(audio)


    if prediction_result:
        is_ai      = prediction_result.get("prediction", 0) == 0
        ai_prob    = prediction_result.get("ai_prob", 0.5) * 100
        human_prob = prediction_result.get("human_prob", 0.5) * 100
        confidence = prediction_result.get("confidence", "")
        risk       = prediction_result.get("risk_level", "")
        label      = prediction_result.get("label", "Unknown")
    else:
        is_ai = None
        ai_prob = human_prob = 50.0
        confidence = risk = label = ""

    accent = COLORS["ai"] if is_ai else COLORS["human"] if is_ai is not None else COLORS["accent"]

   
    fig = plt.figure(figsize=(16, 11), facecolor=COLORS["bg"])
    gs  = gridspec.GridSpec(
        3, 2, figure=fig,
        hspace=0.6, wspace=0.35,
        top=0.83, bottom=0.07,
        left=0.07, right=0.97
    )
    ax_spec  = fig.add_subplot(gs[0, :])   # row 0 full width
    ax_mfcc  = fig.add_subplot(gs[1, 0])   # row 1 left
    ax_pitch = fig.add_subplot(gs[1, 1])   # row 1 right
    ax_feat  = fig.add_subplot(gs[2, :])   # row 2 full width

    for ax in [ax_spec, ax_mfcc, ax_pitch, ax_feat]:
        ax.set_facecolor(COLORS["panel"])
        for sp in ax.spines.values():
            sp.set_edgecolor("#2A2D3A")
        ax.tick_params(colors=COLORS["subtext"], labelsize=8)
        ax.xaxis.label.set_color(COLORS["subtext"])
        ax.yaxis.label.set_color(COLORS["subtext"])

    
    fig.text(0.5, 0.965, "AEGIS AI  —  Voice Analysis Dashboard",
             ha="center", fontsize=17, fontweight="bold",
             color=COLORS["text"], fontfamily="monospace")

    if prediction_result:
        verdict = (
            f"{'⚠  AI VOICE DETECTED' if is_ai else '✓  HUMAN VOICE DETECTED'}"
            f"     AI: {ai_prob:.1f}%   Human: {human_prob:.1f}%"
            f"     Confidence: {confidence}     Risk: {risk}"
        )
        fig.text(0.5, 0.905, verdict,
                 ha="center", fontsize=11, fontweight="bold",
                 color=accent, fontfamily="monospace")


    stft_db = librosa.amplitude_to_db(np.abs(librosa.stft(audio)), ref=np.max)
    img = librosa.display.specshow(
        stft_db, sr=sr,
        x_axis="time", y_axis="hz",
        ax=ax_spec, cmap="magma"
    )
    plt.colorbar(img, ax=ax_spec, format="%+2.0f dB",
                 orientation="vertical").ax.yaxis.set_tick_params(color=COLORS["subtext"])
    ax_spec.set_title(
        "Frequency Spectrogram  —  AI voices show unnaturally uniform horizontal bands",
        color=COLORS["subtext"], fontsize=9, pad=5
    )
    ax_spec.title.set_color(COLORS["subtext"])

   
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
    img2  = librosa.display.specshow(
        mfccs, sr=sr, x_axis="time",
        ax=ax_mfcc, cmap="coolwarm"
    )
    plt.colorbar(img2, ax=ax_mfcc)
    ax_mfcc.set_title(
        "MFCC Heatmap\nAI = unnaturally smooth rows",
        color=COLORS["subtext"], fontsize=9
    )
    ax_mfcc.set_ylabel("MFCC Coefficient", color=COLORS["subtext"])

    f0, voiced_flag, _ = librosa.pyin(
        audio,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C7"),
        sr=sr
    )

    times = librosa.times_like(f0, sr=sr)

    
    ax_pitch.plot(times, f0, color=COLORS["subtext"], linewidth=0.8, alpha=0.3)

    
    if voiced_flag is not None:
        f0_voiced = np.where(voiced_flag, f0, np.nan)
        ax_pitch.plot(times, f0_voiced, color=accent, linewidth=1.8, label="Voiced F0")

    
    f0_vals = f0[voiced_flag] if voiced_flag is not None and np.any(voiced_flag) else np.array([0.0])
    pitch_std = np.nanstd(f0_vals)
    pitch_note = "Flat (AI-like)" if pitch_std < 20 else "Varied (Human-like)"
    ax_pitch.set_title(
        f"Pitch (F0) Track  —  Std: {pitch_std:.1f} Hz  →  {pitch_note}",
        color=COLORS["subtext"], fontsize=9
    )
    ax_pitch.set_xlabel("Time (s)")
    ax_pitch.set_ylabel("Frequency (Hz)")
    ax_pitch.legend(fontsize=7, facecolor=COLORS["panel"],
                    labelcolor=COLORS["text"], framealpha=0.5)

    
    zcr       = float(np.mean(librosa.feature.zero_crossing_rate(audio)))
    rms       = float(np.mean(librosa.feature.rms(y=audio)))
    centroid  = float(np.mean(librosa.feature.spectral_centroid(y=audio, sr=sr)))
    bandwidth = float(np.mean(librosa.feature.spectral_bandwidth(y=audio, sr=sr)))
    contrast  = float(np.mean(librosa.feature.spectral_contrast(y=audio, sr=sr)))
    rolloff   = float(np.mean(librosa.feature.spectral_rolloff(y=audio, sr=sr)))
    mfcc1_std = float(np.std(mfccs[0]))

    feat_names = [
        "ZCR", "RMS Energy", "Spec Centroid\n(÷1000)",
        "Spec Bandwidth\n(÷1000)", "Spec Contrast",
        "Spec Rolloff\n(÷1000)", "MFCC-1 Std"
    ]
    feat_vals = [
        zcr,
        rms,
        centroid  / 1000,
        bandwidth / 1000,
        contrast,
        rolloff   / 1000,
        mfcc1_std
    ]

    bar_color = COLORS["bar_ai"] if is_ai else COLORS["bar_hum"] if is_ai is not None else COLORS["accent"]
    bars = ax_feat.barh(feat_names, feat_vals, color=bar_color, alpha=0.85, height=0.55)

    # Value labels on bars
    for bar, val in zip(bars, feat_vals):
        ax_feat.text(
            bar.get_width() + max(feat_vals) * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}",
            va="center", ha="left",
            color=COLORS["text"], fontsize=8
        )

    ax_feat.set_title(
        "Key Audio Features  —  Values that influenced the AI/Human decision",
        color=COLORS["subtext"], fontsize=9
    )
    ax_feat.set_xlabel("Feature Value (normalized units)", color=COLORS["subtext"])
    ax_feat.invert_yaxis()

    plt.tight_layout(rect=[0, 0, 1, 0.88])
    return fig



def generate_spectrogram(audio_path):
    """
    Simple single spectrogram — backwards compatible with old app.py calls.
    For full dashboard use generate_full_report() instead.
    """
    audio, sr = librosa.load(audio_path, sr=22050)
    fig, ax   = plt.subplots(figsize=(10, 3), facecolor=COLORS["bg"])
    ax.set_facecolor(COLORS["panel"])

    spec = librosa.amplitude_to_db(np.abs(librosa.stft(audio)), ref=np.max)
    img  = librosa.display.specshow(spec, sr=sr,
                                    x_axis="time", y_axis="hz",
                                    ax=ax, cmap="magma")
    plt.colorbar(img, ax=ax, format="%+2.0f dB")
    ax.set_title("Voice Spectrogram", color=COLORS["text"])
    ax.tick_params(colors=COLORS["subtext"])
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    import sys, os
    test_file = sys.argv[1] if len(sys.argv) > 1 else "../data/Ai_voice/ai_voice1.wav"

    if not os.path.exists(test_file):
        print(f"Usage: python visualize.py path/to/audio.wav")
        print(f"File not found: {test_file}")
        exit(1)

    
    mock_result = {
        "label"      : "AI Voice",
        "prediction" : 0,
        "ai_prob"    : 0.987,
        "human_prob" : 0.013,
        "confidence" : "HIGH",
        "risk_level" : "HIGH",
    }

    fig = generate_full_report(test_file, mock_result)
    out = "aegis_report.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=COLORS["bg"])
    print(f"Saved → {out}")
    plt.show()