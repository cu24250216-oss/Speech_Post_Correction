from modules.asr import transcribe_audio
from modules.correction import correct_text

audio_path = "uploads/test.wav"

print("Starting ASR...")

# Step 1: Speech recognition
transcription = transcribe_audio(audio_path)

print("\nOriginal Transcription:")
print(transcription)

# Step 2: Contextual text correction
corrected_text = correct_text(transcription)

print("\nCorrected Transcription:")
print(corrected_text)

print("\nPIPELINE COMPLETED SUCCESSFULLY!")