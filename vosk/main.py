import json
import wave
from vosk import Model, KaldiRecognizer

# Load model (path to the unzipped model folder)
model = Model("model")
wf = wave.open("audio_sample/audio2.wav", "rb")

# Setup recognizer
rec = KaldiRecognizer(model, wf.getframerate())

# Read audio and process
results = []
while True:
    data = wf.readframes(4000)
    if len(data) == 0:
        break
    if rec.AcceptWaveform(data):
        results.append(json.loads(rec.Result()))

results.append(json.loads(rec.FinalResult()))

# Print transcript
transcript = " ".join([res.get("text", "") for res in results])
print("Transcript:", transcript)
