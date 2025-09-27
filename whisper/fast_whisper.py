from faster_whisper import WhisperModel

model_size = "medium.en"  # tiny.en, base.en, small.en, etc.
model = WhisperModel(model_size, device="cpu")  # CPU-only

segments, info = model.transcribe("audio_sample/english.wav")

transcript = ""
for segment in segments:
    transcript += segment.text + " "

print("Transcript:\n", transcript)
