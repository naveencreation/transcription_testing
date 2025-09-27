# whisperx_simple_fixed.py
import os
from pathlib import Path
import torch
import whisperx

# -----------------------
# CONFIGURATION
# -----------------------
AUDIO_FILE = "audio_sample/english.wav"       # input audio file
OUTPUT_FOLDER = "whisperx_transcript"         # folder to save outputs
MODEL = "medium.en"                               # Whisper model: tiny, base, small, medium, large-v2
LANGUAGE = "en"
DIARIZATION = True                             # enable speaker separation

# -----------------------
# CREATE OUTPUT FOLDER
# -----------------------
Path(OUTPUT_FOLDER).mkdir(parents=True, exist_ok=True)

# -----------------------
# LOAD WHISPERX MODEL
# -----------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
compute_type = "float16" if torch.cuda.is_available() else "float32"

print("[INFO] Loading WhisperX model...")
model = whisperx.load_model(MODEL, device, compute_type=compute_type)

# -----------------------
# TRANSCRIBE AUDIO
# -----------------------
print(f"[INFO] Transcribing audio: {AUDIO_FILE}...")
result = model.transcribe(AUDIO_FILE, language=LANGUAGE)

# -----------------------
# ALIGN WORD-LEVEL TIMESTAMPS
# -----------------------
print("[INFO] Aligning word-level timestamps...")
# NOTE: positional arguments only, do NOT use keywords like segments=
aligned_result = whisperx.align(
    result["segments"],  # first positional argument: segments
    model,               # second: model
    AUDIO_FILE,          # third: audio file path
    device               # fourth: device ('cpu' or 'cuda')
)

# -----------------------
# SPEAKER DIARIZATION
# -----------------------
if DIARIZATION:
    print("[INFO] Performing speaker diarization...")
    diarization_model = whisperx.DiarizationPipeline(use_auth_token=None)
    diarization = diarization_model(AUDIO_FILE)
    aligned_result = whisperx.assign_speaker_labels(aligned_result, diarization)

# -----------------------
# SAVE OUTPUTS
# -----------------------
txt_output = os.path.join(OUTPUT_FOLDER, "transcript.txt")
srt_output = os.path.join(OUTPUT_FOLDER, "transcript.srt")

# Save plain TXT (raw transcript)
with open(txt_output, "w", encoding="utf-8") as f:
    for seg in aligned_result["segments"]:
        f.write(seg["text"].strip() + " ")

# Save SRT (subtitle format)
whisperx.write_srt(aligned_result["segments"], srt_output)

print(f"[SUCCESS] Transcript saved to '{OUTPUT_FOLDER}'")
print(f"TXT: {txt_output}")
print(f"SRT: {srt_output}")
