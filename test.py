from src.preprocess import preprocess_audio
from src.feature_extraction import extract_features

audio = preprocess_audio("data/Ai_voice/ai_voice1.wav")

features = extract_features(audio)

print(features.shape)
print(features)