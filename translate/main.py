from transformers import MarianMTModel, MarianTokenizer
from langdetect import detect
import torch

def load_translation_model(src_lang: str):
    """
    Load MarianMT model for given source language to English.
    Example: 'fr' -> 'opus-mt-fr-en'
    """
    model_name = f"Helsinki-NLP/opus-mt-{src_lang}-en"
    try:
        tokenizer = MarianTokenizer.from_pretrained(model_name)
        model = MarianMTModel.from_pretrained(model_name)
        return tokenizer, model
    except Exception as e:
        raise ValueError(f"Model for {src_lang}->en not found. Error: {e}")

def translate_chunks(text_chunks, tokenizer, model):
    translated_chunks = []
    for chunk in text_chunks:
        inputs = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True)
        with torch.no_grad():
            translated_tokens = model.generate(**inputs, max_length=512)
        translated_text = tokenizer.decode(translated_tokens[0], skip_special_tokens=True)
        translated_chunks.append(translated_text)
    return translated_chunks

def chunk_text(text, max_words=200):
    """
    Split text into chunks by word count to avoid token overflow.
    """
    words = text.split()
    return [" ".join(words[i:i+max_words]) for i in range(0, len(words), max_words)]

def translate_file(input_file, output_file):
    # Read transcript
    with open(input_file, "r", encoding="utf-8") as f:
        transcript = f.read()

    # Detect source language
    src_lang = detect(transcript)
    print(f"[INFO] Detected source language: {src_lang}")

    # Load MarianMT
    tokenizer, model = load_translation_model(src_lang)

    # Split into chunks
    chunks = chunk_text(transcript, max_words=200)

    # Translate chunks
    translated_chunks = translate_chunks(chunks, tokenizer, model)

    # Join into final text
    translated_text = "\n".join(translated_chunks)

    # Save to file
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(translated_text)

    print(f"✅ Translation complete. Saved to {output_file}")

# Example usage
if __name__ == "__main__":
    translate_file("translate/sample_transcript/transcript.txt", "translated.txt")
