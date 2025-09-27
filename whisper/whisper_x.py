# import whisperx

# # Load the model on CPU
# model = whisperx.load_model(
#     "small.en",
#     device="cpu",
#     compute_type="float32"  # Important for CPU
# )

# # Transcribe
# result = model.transcribe("audio_sample/english.wav", language="en")
# print(result["segments"])


















import os
import whisperx

# -----------------------------
# 1️⃣ Load model on CPU
# -----------------------------
model = whisperx.load_model(
    "medium.en", 
    device="cpu",          # CPU mode; use "cuda" if GPU available
    compute_type="float32"  # Required for CPU
)

# -----------------------------
# 2️⃣ Transcribe audio
# -----------------------------
audio_file = "audio_sample/english.wav"
result = model.transcribe(audio_file, language="en")

# -----------------------------
# 3️⃣ Prepare output folder
# -----------------------------
output_folder = "whisperx_transcript"
os.makedirs(output_folder, exist_ok=True)

# -----------------------------
# 4️⃣ Save transcript as text
# -----------------------------
# You can save the full transcription or segmented
transcript_path = os.path.join(output_folder, "transcript.txt")

with open(transcript_path, "w", encoding="utf-8") as f:
    for segment in result["segments"]:
        start = segment["start"]
        end = segment["end"]
        text = segment["text"].strip()
        f.write(f"[{start:.2f} - {end:.2f}] {text}\n")

print(f"Transcript saved at: {transcript_path}")
