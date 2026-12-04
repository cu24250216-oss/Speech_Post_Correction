from modules.asr import speech_to_text

audio_file = "uploads/test.wav"

text = speech_to_text(audio_file)

print("ASR Transcript:")
print(text)