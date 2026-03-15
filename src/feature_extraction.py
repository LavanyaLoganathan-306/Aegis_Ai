import librosa
import numpy as np



EXPECTED_FEATURE_LENGTH = 108 


def extract_features(audio, sr=22050):
    
    audio = np.array(audio, dtype=np.float32)

    if len(audio) == 0 or np.max(np.abs(audio)) < 1e-6:
        return np.zeros((1, EXPECTED_FEATURE_LENGTH), dtype=np.float32)

    
    audio = librosa.util.normalize(audio)

    feature_parts = []

    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
    feature_parts.append(np.mean(mfccs, axis=1))   
    feature_parts.append(np.std(mfccs, axis=1))    

   
    delta_mfccs = librosa.feature.delta(mfccs)
    feature_parts.append(np.mean(delta_mfccs, axis=1))   


    delta2_mfccs = librosa.feature.delta(mfccs, order=2)
    feature_parts.append(np.mean(delta2_mfccs, axis=1))  # 13

    chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
    feature_parts.append(np.mean(chroma, axis=1))  # 12

    
    contrast = librosa.feature.spectral_contrast(y=audio, sr=sr)
    feature_parts.append(np.mean(contrast, axis=1))  # 7


    mel = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=20)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    feature_parts.append(np.mean(mel_db, axis=1))  

    harmonic = librosa.effects.harmonic(audio)
    tonnetz = librosa.feature.tonnetz(y=harmonic, sr=sr)
    feature_parts.append(np.mean(tonnetz, axis=1))  

    zcr = librosa.feature.zero_crossing_rate(audio)
    feature_parts.append([np.mean(zcr), np.std(zcr)])  
    centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)
    feature_parts.append([np.mean(centroid), np.std(centroid)])  

    
    bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=sr)
    feature_parts.append([np.mean(bandwidth), np.std(bandwidth)])  # 2

    rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr)
    feature_parts.append([np.mean(rolloff), np.std(rolloff)])  # 2

    rms = librosa.feature.rms(y=audio)
    feature_parts.append([np.mean(rms), np.std(rms)])  # 2


    f0, voiced_flag, _ = librosa.pyin(
        audio,
        fmin=librosa.note_to_hz('C2'),  
        fmax=librosa.note_to_hz('C7'),  
        sr=sr
    )
    f0_vals = f0[voiced_flag] if voiced_flag is not None else np.array([])
    if len(f0_vals) > 1:
        pitch_mean  = np.mean(f0_vals)
        pitch_std   = np.std(f0_vals)
        pitch_range = np.ptp(f0_vals)   
    else:
        pitch_mean = pitch_std = pitch_range = 0.0
    feature_parts.append([pitch_mean, pitch_std, pitch_range])  

    features = np.hstack([np.ravel(p) for p in feature_parts]).astype(np.float32)

    if len(features) < EXPECTED_FEATURE_LENGTH:
        features = np.pad(features, (0, EXPECTED_FEATURE_LENGTH - len(features)))
    else:
        features = features[:EXPECTED_FEATURE_LENGTH]

    return features.reshape(1, -1)
