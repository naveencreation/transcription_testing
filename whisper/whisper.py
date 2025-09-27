import whisper
import os

# Load English-only model (CPU-friendly)
model = whisper.load_model("base.en")  # base.en for decent accuracy

# Path to your audio file
audio_path = "audio_sample/english.wav"

# Check if audio exists
if not os.path.exists(audio_path):
    print(f"Audio file not found: {audio_path}")
    exit()

# Transcribe
print("Transcribing... please wait.")
result = model.transcribe(audio_path)

# Print the transcript
print("\n--- Transcript ---\n")
print(result["text"])
