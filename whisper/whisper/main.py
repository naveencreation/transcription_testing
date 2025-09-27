# #!/usr/bin/env python3
# """
# Robust WhisperX Audio Transcription Script
# ==========================================

# A production-ready script for audio transcription with comprehensive error handling,
# dependency validation, and support for multiple audio formats.

# Requirements:
# - Python 3.8+
# - whisperx
# - torch
# - torchaudio
# - ffmpeg (system dependency)

# Installation:
# pip install whisperx torch torchaudio
# # For Windows: pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
# # Install ffmpeg: https://ffmpeg.org/download.html

# Author: AI Assistant
# Date: 2025
# """

# import os
# import sys
# import json
# import logging
# import traceback
# import subprocess
# from pathlib import Path
# from typing import Optional, Dict, Any, List
# import argparse
# from datetime import datetime

# # Configure logging
# logging.basicConfig(
#     level=logging.INFO,
#     format='%(asctime)s - %(levelname)s - %(message)s',
#     handlers=[
#         logging.FileHandler('whisperx_transcription.log'),
#         logging.StreamHandler(sys.stdout)
#     ]
# )
# logger = logging.getLogger(__name__)

# class DependencyError(Exception):
#     """Custom exception for dependency issues"""
#     pass

# class TranscriptionError(Exception):
#     """Custom exception for transcription issues"""
#     pass

# class RobustWhisperX:
#     """
#     A robust WhisperX wrapper with comprehensive error handling and validation
#     """
    
#     SUPPORTED_MODELS = [
#         "tiny", "tiny.en", "base", "base.en", "small", "small.en",
#         "medium", "medium.en", "large", "large-v1", "large-v2", "large-v3"
#     ]
    
#     SUPPORTED_LANGUAGES = [
#         "en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr", "pl", "ca",
#         "nl", "ar", "sv", "it", "id", "hi", "fi", "vi", "he", "uk", "el", "ms",
#         "cs", "ro", "da", "hu", "ta", "no", "th", "ur", "hr", "bg", "lt", "la",
#         "mi", "ml", "cy", "sk", "te", "fa", "lv", "bn", "sr", "az", "sl", "kn",
#         "et", "mk", "br", "eu", "is", "hy", "ne", "mn", "bs", "kk", "sq", "sw",
#         "gl", "mr", "pa", "si", "km", "sn", "yo", "so", "af", "oc", "ka", "be",
#         "tg", "sd", "gu", "am", "yi", "lo", "uz", "fo", "ht", "ps", "tk", "nn",
#         "mt", "sa", "lb", "my", "bo", "tl", "mg", "as", "tt", "haw", "ln", "ha",
#         "ba", "jw", "su"
#     ]
    
#     SUPPORTED_EXTENSIONS = ['.wav', '.mp3', '.m4a', '.flac', '.ogg', '.wma', '.aac', '.mp4', '.mkv', '.avi']
    
#     def __init__(self, config: Optional[Dict[str, Any]] = None):
#         """Initialize RobustWhisperX with configuration"""
#         self.config = self._load_config(config)
#         self.model = None
#         self.device = None
#         self.compute_type = None
#         self.diarization_model = None
        
#     def _load_config(self, config: Optional[Dict[str, Any]]) -> Dict[str, Any]:
#         """Load and validate configuration"""
#         default_config = {
#             "model": "base.en",
#             "language": "en",
#             "diarization": False,
#             "output_folder": "transcripts",
#             "output_formats": ["txt", "srt", "json"],
#             "chunk_size": 30,  # seconds
#             "max_file_size_mb": 1000,
#             "hf_token": None,  # Hugging Face token for diarization
#             "batch_size": 16,
#             "temperature": 0.0,
#             "word_timestamps": True,
#             "vad_filter": True,
#             "vad_parameters": {
#                 "threshold": 0.5,
#                 "min_speech_duration_ms": 250,
#                 "max_speech_duration_s": 30,
#                 "min_silence_duration_ms": 100,
#                 "speech_pad_ms": 30
#             }
#         }
        
#         if config:
#             default_config.update(config)
            
#         # Validate configuration
#         self._validate_config(default_config)
        
#         return default_config
    
#     def _validate_config(self, config: Dict[str, Any]):
#         """Validate configuration parameters"""
#         if config["model"] not in self.SUPPORTED_MODELS:
#             raise ValueError(f"Unsupported model: {config['model']}. "
#                            f"Supported models: {', '.join(self.SUPPORTED_MODELS)}")
        
#         if config["language"] not in self.SUPPORTED_LANGUAGES:
#             raise ValueError(f"Unsupported language: {config['language']}. "
#                            f"Supported languages: {', '.join(self.SUPPORTED_LANGUAGES)}")
        
#         supported_formats = ["txt", "srt", "json", "vtt", "tsv"]
#         for fmt in config["output_formats"]:
#             if fmt not in supported_formats:
#                 raise ValueError(f"Unsupported output format: {fmt}. "
#                                f"Supported formats: {', '.join(supported_formats)}")
    
#     def check_dependencies(self):
#         """Check all required dependencies"""
#         logger.info("Checking dependencies...")
        
#         # Check Python packages
#         required_packages = {
#             "torch": "PyTorch",
#             "whisperx": "WhisperX",
#             "torchaudio": "TorchAudio"
#         }
        
#         missing_packages = []
#         for package, name in required_packages.items():
#             try:
#                 __import__(package)
#                 logger.info(f"✓ {name} is installed")
#             except ImportError:
#                 missing_packages.append(package)
#                 logger.error(f"✗ {name} is NOT installed")
        
#         if missing_packages:
#             raise DependencyError(
#                 f"Missing packages: {', '.join(missing_packages)}. "
#                 f"Install with: pip install {' '.join(missing_packages)}"
#             )
        
#         # Check FFmpeg
#         try:
#             result = subprocess.run(
#                 ["ffmpeg", "-version"], 
#                 capture_output=True, 
#                 text=True, 
#                 timeout=10
#             )
#             if result.returncode == 0:
#                 logger.info("✓ FFmpeg is installed")
#             else:
#                 raise DependencyError("FFmpeg is installed but not working properly")
#         except (subprocess.TimeoutExpired, FileNotFoundError):
#             logger.warning("⚠ FFmpeg not found. Some audio formats may not work.")
#             logger.info("Install FFmpeg from: https://ffmpeg.org/download.html")
        
#         # Check CUDA availability
#         try:
#             import torch
#             if torch.cuda.is_available():
#                 logger.info(f"✓ CUDA is available - GPU: {torch.cuda.get_device_name(0)}")
#                 self.device = "cuda"
#                 self.compute_type = "float16"
#             else:
#                 logger.info("ℹ CUDA not available, using CPU")
#                 self.device = "cpu"
#                 self.compute_type = "float32"
#         except Exception as e:
#             logger.warning(f"Error checking CUDA: {e}")
#             self.device = "cpu"
#             self.compute_type = "float32"
    
#     def validate_audio_file(self, audio_path: str) -> Path:
#         """Validate audio file exists and is supported"""
#         audio_file = Path(audio_path)
        
#         if not audio_file.exists():
#             raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
#         if not audio_file.is_file():
#             raise ValueError(f"Path is not a file: {audio_path}")
        
#         if audio_file.suffix.lower() not in self.SUPPORTED_EXTENSIONS:
#             logger.warning(f"File extension {audio_file.suffix} may not be supported. "
#                           f"Supported extensions: {', '.join(self.SUPPORTED_EXTENSIONS)}")
        
#         # Check file size
#         file_size_mb = audio_file.stat().st_size / (1024 * 1024)
#         if file_size_mb > self.config["max_file_size_mb"]:
#             raise ValueError(f"File too large: {file_size_mb:.1f}MB. "
#                            f"Maximum allowed: {self.config['max_file_size_mb']}MB")
        
#         logger.info(f"✓ Audio file validated: {audio_file} ({file_size_mb:.1f}MB)")
#         return audio_file
    
#     def load_model(self):
#         """Load WhisperX model with error handling"""
#         if self.model is not None:
#             logger.info("Model already loaded")
#             return
        
#         try:
#             logger.info(f"Loading WhisperX model: {self.config['model']} on {self.device}")
            
#             import whisperx
            
#             # Load model with retry logic
#             max_retries = 3
#             for attempt in range(max_retries):
#                 try:
#                     self.model = whisperx.load_model(
#                         self.config["model"], 
#                         self.device, 
#                         compute_type=self.compute_type,
#                         language=self.config["language"] if not self.config["model"].endswith(".en") else None,
#                         vad_options=self.config["vad_parameters"] if self.config["vad_filter"] else None
#                     )
#                     break
#                 except Exception as e:
#                     if attempt == max_retries - 1:
#                         raise TranscriptionError(f"Failed to load model after {max_retries} attempts: {e}")
#                     logger.warning(f"Model loading attempt {attempt + 1} failed: {e}. Retrying...")
            
#             logger.info("✓ Model loaded successfully")
            
#         except Exception as e:
#             raise TranscriptionError(f"Failed to load WhisperX model: {e}")
    
#     def load_diarization_model(self):
#         """Load speaker diarization model"""
#         if not self.config["diarization"]:
#             return
        
#         if self.diarization_model is not None:
#             logger.info("Diarization model already loaded")
#             return
        
#         try:
#             logger.info("Loading speaker diarization model...")
            
#             import whisperx
            
#             self.diarization_model = whisperx.DiarizationPipeline(
#                 use_auth_token=self.config["hf_token"],
#                 device=self.device
#             )
            
#             logger.info("✓ Diarization model loaded successfully")
            
#         except Exception as e:
#             logger.error(f"Failed to load diarization model: {e}")
#             logger.info("Continuing without speaker diarization...")
#             self.config["diarization"] = False
    
#     def transcribe_audio(self, audio_path: str) -> Dict[str, Any]:
#         """Transcribe audio with comprehensive error handling"""
#         try:
#             logger.info(f"Starting transcription: {audio_path}")
            
#             import whisperx
            
#             # Initial transcription
#             result = self.model.transcribe(
#                 str(audio_path),
#                 batch_size=self.config["batch_size"],
#                 language=self.config["language"],
#                 temperature=self.config["temperature"],
#                 word_timestamps=self.config["word_timestamps"]
#             )
            
#             if not result.get("segments"):
#                 logger.warning("No speech detected in audio file")
#                 return {"segments": [], "language": self.config["language"]}
            
#             logger.info(f"✓ Initial transcription completed: {len(result['segments'])} segments")
            
#             # Word-level alignment
#             if self.config["word_timestamps"]:
#                 logger.info("Performing word-level alignment...")
#                 try:
#                     model_a, metadata = whisperx.load_align_model(
#                         language_code=result["language"], 
#                         device=self.device
#                     )
                    
#                     result = whisperx.align(
#                         result["segments"],
#                         model_a,
#                         metadata,
#                         str(audio_path),
#                         self.device,
#                         return_char_alignments=False
#                     )
#                     logger.info("✓ Word-level alignment completed")
                    
#                 except Exception as e:
#                     logger.warning(f"Word alignment failed: {e}. Continuing without alignment...")
            
#             # Speaker diarization
#             if self.config["diarization"] and self.diarization_model:
#                 logger.info("Performing speaker diarization...")
#                 try:
#                     diarize_segments = self.diarization_model(str(audio_path))
#                     result = whisperx.assign_speaker_labels(result, diarize_segments)
#                     logger.info("✓ Speaker diarization completed")
                    
#                 except Exception as e:
#                     logger.warning(f"Speaker diarization failed: {e}. Continuing without diarization...")
            
#             return result
            
#         except Exception as e:
#             raise TranscriptionError(f"Transcription failed: {e}")
    
#     def save_outputs(self, result: Dict[str, Any], audio_path: str, output_folder: str):
#         """Save transcription results in multiple formats"""
#         output_path = Path(output_folder)
#         output_path.mkdir(parents=True, exist_ok=True)
        
#         audio_name = Path(audio_path).stem
#         timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
#         saved_files = []
        
#         try:
#             import whisperx
            
#             for format_type in self.config["output_formats"]:
#                 try:
#                     if format_type == "txt":
#                         # Plain text transcript
#                         txt_file = output_path / f"{audio_name}_{timestamp}.txt"
#                         with open(txt_file, "w", encoding="utf-8") as f:
#                             for segment in result.get("segments", []):
#                                 speaker = f"[{segment.get('speaker', 'Unknown')}] " if segment.get('speaker') else ""
#                                 f.write(f"{speaker}{segment['text'].strip()}\n")
#                         saved_files.append(txt_file)
#                         logger.info(f"✓ Saved TXT: {txt_file}")
                    
#                     elif format_type == "srt":
#                         # SRT subtitle format
#                         srt_file = output_path / f"{audio_name}_{timestamp}.srt"
#                         whisperx.write_srt(result.get("segments", []), str(srt_file))
#                         saved_files.append(srt_file)
#                         logger.info(f"✓ Saved SRT: {srt_file}")
                    
#                     elif format_type == "vtt":
#                         # WebVTT format
#                         vtt_file = output_path / f"{audio_name}_{timestamp}.vtt"
#                         whisperx.write_vtt(result.get("segments", []), str(vtt_file))
#                         saved_files.append(vtt_file)
#                         logger.info(f"✓ Saved VTT: {vtt_file}")
                    
#                     elif format_type == "tsv":
#                         # Tab-separated values
#                         tsv_file = output_path / f"{audio_name}_{timestamp}.tsv"
#                         whisperx.write_tsv(result.get("segments", []), str(tsv_file))
#                         saved_files.append(tsv_file)
#                         logger.info(f"✓ Saved TSV: {tsv_file}")
                    
#                     elif format_type == "json":
#                         # JSON format with full metadata
#                         json_file = output_path / f"{audio_name}_{timestamp}.json"
#                         with open(json_file, "w", encoding="utf-8") as f:
#                             json.dump(result, f, indent=2, ensure_ascii=False)
#                         saved_files.append(json_file)
#                         logger.info(f"✓ Saved JSON: {json_file}")
                
#                 except Exception as e:
#                     logger.error(f"Failed to save {format_type} format: {e}")
        
#         except Exception as e:
#             logger.error(f"Error during output saving: {e}")
        
#         return saved_files
    
#     def transcribe_file(self, audio_path: str, output_folder: Optional[str] = None) -> Dict[str, Any]:
#         """Complete transcription pipeline for a single file"""
#         try:
#             # Validation
#             audio_file = self.validate_audio_file(audio_path)
            
#             # Setup output folder
#             if output_folder is None:
#                 output_folder = self.config["output_folder"]
            
#             # Load models
#             self.load_model()
#             self.load_diarization_model()
            
#             # Transcribe
#             result = self.transcribe_audio(str(audio_file))
            
#             # Save outputs
#             saved_files = self.save_outputs(result, str(audio_file), output_folder)
            
#             # Create summary
#             summary = {
#                 "audio_file": str(audio_file),
#                 "duration": result.get("duration", "unknown"),
#                 "language": result.get("language", self.config["language"]),
#                 "segments_count": len(result.get("segments", [])),
#                 "word_count": sum(len(seg.get("text", "").split()) for seg in result.get("segments", [])),
#                 "speakers_count": len(set(seg.get("speaker", "Unknown") for seg in result.get("segments", []) if seg.get("speaker"))),
#                 "saved_files": [str(f) for f in saved_files],
#                 "timestamp": datetime.now().isoformat()
#             }
            
#             logger.info(f"✓ Transcription completed successfully!")
#             logger.info(f"  - Segments: {summary['segments_count']}")
#             logger.info(f"  - Words: {summary['word_count']}")
#             if self.config["diarization"]:
#                 logger.info(f"  - Speakers: {summary['speakers_count']}")
#             logger.info(f"  - Output files: {len(saved_files)}")
            
#             return {**result, "summary": summary}
        
#         except Exception as e:
#             logger.error(f"Transcription failed: {e}")
#             logger.error(f"Full traceback:\n{traceback.format_exc()}")
#             raise

# def parse_arguments():
#     """Parse command line arguments"""
#     parser = argparse.ArgumentParser(
#         description="Robust WhisperX Audio Transcription Tool",
#         formatter_class=argparse.RawDescriptionHelpFormatter,
#         epilog="""
# Examples:
#   python whisperx_robust.py audio.wav
#   python whisperx_robust.py audio.mp3 --model medium --language en --diarization
#   python whisperx_robust.py audio.wav --output-folder ./outputs --formats txt srt json
#         """
#     )
    
#     parser.add_argument("audio_file", help="Path to audio file")
#     parser.add_argument("--model", default="base", choices=RobustWhisperX.SUPPORTED_MODELS,
#                        help="Whisper model to use (default: base)")
#     parser.add_argument("--language", default="en", choices=RobustWhisperX.SUPPORTED_LANGUAGES,
#                        help="Audio language (default: en)")
#     parser.add_argument("--output-folder", default="transcripts",
#                        help="Output folder (default: transcripts)")
#     parser.add_argument("--formats", nargs="+", default=["txt", "srt"],
#                        choices=["txt", "srt", "json", "vtt", "tsv"],
#                        help="Output formats (default: txt srt)")
#     parser.add_argument("--diarization", action="store_true",
#                        help="Enable speaker diarization")
#     parser.add_argument("--hf-token", help="Hugging Face token for diarization")
#     parser.add_argument("--batch-size", type=int, default=16,
#                        help="Batch size for transcription (default: 16)")
#     parser.add_argument("--temperature", type=float, default=0.0,
#                        help="Sampling temperature (default: 0.0)")
#     parser.add_argument("--no-word-timestamps", action="store_true",
#                        help="Disable word-level timestamps")
#     parser.add_argument("--no-vad", action="store_true",
#                        help="Disable voice activity detection")
#     parser.add_argument("--check-deps", action="store_true",
#                        help="Check dependencies and exit")
    
#     return parser.parse_args()

# def main():
#     """Main function"""
#     args = parse_arguments()
    
#     # Configuration from arguments
#     config = {
#         "model": args.model,
#         "language": args.language,
#         "output_folder": args.output_folder,
#         "output_formats": args.formats,
#         "diarization": args.diarization,
#         "hf_token": args.hf_token,
#         "batch_size": args.batch_size,
#         "temperature": args.temperature,
#         "word_timestamps": not args.no_word_timestamps,
#         "vad_filter": not args.no_vad
#     }
    
#     try:
#         # Initialize transcriber
#         transcriber = RobustWhisperX(config)
        
#         # Check dependencies
#         transcriber.check_dependencies()
        
#         if args.check_deps:
#             logger.info("✓ All dependencies checked successfully!")
#             return
        
#         # Run transcription
#         result = transcriber.transcribe_file(args.audio_file, args.output_folder)
        
#         print("\n" + "="*50)
#         print("TRANSCRIPTION COMPLETED SUCCESSFULLY!")
#         print("="*50)
#         print(f"Audio file: {result['summary']['audio_file']}")
#         print(f"Language: {result['summary']['language']}")
#         print(f"Segments: {result['summary']['segments_count']}")
#         print(f"Words: {result['summary']['word_count']}")
#         if config["diarization"]:
#             print(f"Speakers: {result['summary']['speakers_count']}")
#         print(f"Output files:")
#         for file_path in result['summary']['saved_files']:
#             print(f"  - {file_path}")
#         print("="*50)
        
#     except KeyboardInterrupt:
#         logger.info("Transcription interrupted by user")
#         sys.exit(1)
#     except Exception as e:
#         logger.error(f"Fatal error: {e}")
#         sys.exit(1)

# if __name__ == "__main__":
#     main()


































#!/usr/bin/env python3
"""
Robust WhisperX Audio Transcription Script
==========================================

A production-ready script for audio transcription with comprehensive error handling,
dependency validation, and support for multiple audio formats.

Requirements:
- Python 3.8+
- whisperx
- torch
- torchaudio
- ffmpeg (system dependency)

Installation:
pip install whisperx torch torchaudio
# For Windows: pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
# Install ffmpeg: https://ffmpeg.org/download.html

Author: AI Assistant
Date: 2025
"""

import os
import sys
import json
import logging
import traceback
import subprocess
from pathlib import Path
from typing import Optional, Dict, Any, List
import argparse
from datetime import datetime

# Configure logging with Windows console compatibility
def setup_logging():
    """Setup logging with proper encoding handling for Windows"""
    import locale
    
    # Get system encoding, fallback to utf-8
    try:
        system_encoding = locale.getpreferredencoding()
        if system_encoding.lower() in ['cp1252', 'ascii']:
            # Force UTF-8 for better Unicode support
            console_encoding = 'utf-8'
        else:
            console_encoding = system_encoding
    except:
        console_encoding = 'utf-8'
    
    # Create file handler with UTF-8 encoding
    file_handler = logging.FileHandler('whisperx_transcription.log', encoding='utf-8')
    file_handler.setLevel(logging.INFO)
    
    # Create console handler with safe encoding
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    
    # Create formatter
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    # Configure root logger
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger

logger = setup_logging()

class DependencyError(Exception):
    """Custom exception for dependency issues"""
    pass

class TranscriptionError(Exception):
    """Custom exception for transcription issues"""
    pass

class RobustWhisperX:
    """
    A robust WhisperX wrapper with comprehensive error handling and validation
    """
    
    SUPPORTED_MODELS = [
        "tiny", "tiny.en", "base", "base.en", "small", "small.en",
        "medium", "medium.en", "large", "large-v1", "large-v2", "large-v3"
    ]
    
    SUPPORTED_LANGUAGES = [
        "en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr", "pl", "ca",
        "nl", "ar", "sv", "it", "id", "hi", "fi", "vi", "he", "uk", "el", "ms",
        "cs", "ro", "da", "hu", "ta", "no", "th", "ur", "hr", "bg", "lt", "la",
        "mi", "ml", "cy", "sk", "te", "fa", "lv", "bn", "sr", "az", "sl", "kn",
        "et", "mk", "br", "eu", "is", "hy", "ne", "mn", "bs", "kk", "sq", "sw",
        "gl", "mr", "pa", "si", "km", "sn", "yo", "so", "af", "oc", "ka", "be",
        "tg", "sd", "gu", "am", "yi", "lo", "uz", "fo", "ht", "ps", "tk", "nn",
        "mt", "sa", "lb", "my", "bo", "tl", "mg", "as", "tt", "haw", "ln", "ha",
        "ba", "jw", "su"
    ]
    
    SUPPORTED_EXTENSIONS = ['.wav', '.mp3', '.m4a', '.flac', '.ogg', '.wma', '.aac', '.mp4', '.mkv', '.avi']
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize RobustWhisperX with configuration"""
        self.config = self._load_config(config)
        self.model = None
        self.device = None
        self.compute_type = None
        self.diarization_model = None
        
    def _load_config(self, config: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Load and validate configuration"""
        default_config = {
            "model": "base",
            "language": "en",
            "diarization": False,
            "output_folder": "transcripts",
            "output_formats": ["txt", "srt", "json"],
            "chunk_size": 30,  # seconds
            "max_file_size_mb": 1000,
            "hf_token": None,  # Hugging Face token for diarization
            "batch_size": 16,
            "temperature": 0.0,
            "word_timestamps": True,
            "vad_filter": True,
            "vad_parameters": {
                "threshold": 0.5,
                "min_speech_duration_ms": 250,
                "max_speech_duration_s": 30,
                "min_silence_duration_ms": 100,
                "speech_pad_ms": 30
            }
        }
        
        if config:
            default_config.update(config)
            
        # Validate configuration
        self._validate_config(default_config)
        
        return default_config
    
    def _validate_config(self, config: Dict[str, Any]):
        """Validate configuration parameters"""
        if config["model"] not in self.SUPPORTED_MODELS:
            raise ValueError(f"Unsupported model: {config['model']}. "
                           f"Supported models: {', '.join(self.SUPPORTED_MODELS)}")
        
        if config["language"] not in self.SUPPORTED_LANGUAGES:
            raise ValueError(f"Unsupported language: {config['language']}. "
                           f"Supported languages: {', '.join(self.SUPPORTED_LANGUAGES)}")
        
        supported_formats = ["txt", "srt", "json", "vtt", "tsv"]
        for fmt in config["output_formats"]:
            if fmt not in supported_formats:
                raise ValueError(f"Unsupported output format: {fmt}. "
                               f"Supported formats: {', '.join(supported_formats)}")
    
    def check_dependencies(self):
        """Check all required dependencies"""
        logger.info("Checking dependencies...")
        
        # Use Windows-safe symbols
        check_mark = "[OK]"
        cross_mark = "[ERROR]"
        info_mark = "[INFO]"
        warn_mark = "[WARN]"
        
        # Check Python packages
        required_packages = {
            "torch": "PyTorch",
            "whisperx": "WhisperX",
            "torchaudio": "TorchAudio"
        }
        
        missing_packages = []
        for package, name in required_packages.items():
            try:
                __import__(package)
                logger.info(f"{check_mark} {name} is installed")
            except ImportError:
                missing_packages.append(package)
                logger.error(f"{cross_mark} {name} is NOT installed")
        
        if missing_packages:
            raise DependencyError(
                f"Missing packages: {', '.join(missing_packages)}. "
                f"Install with: pip install {' '.join(missing_packages)}"
            )
        
        # Check FFmpeg
        try:
            result = subprocess.run(
                ["ffmpeg", "-version"], 
                capture_output=True, 
                text=True, 
                timeout=10
            )
            if result.returncode == 0:
                logger.info(f"{check_mark} FFmpeg is installed")
            else:
                raise DependencyError("FFmpeg is installed but not working properly")
        except (subprocess.TimeoutExpired, FileNotFoundError):
            logger.warning(f"{warn_mark} FFmpeg not found. Some audio formats may not work.")
            logger.info("Install FFmpeg from: https://ffmpeg.org/download.html")
        
        # Check CUDA availability
        try:
            import torch
            if torch.cuda.is_available():
                logger.info(f"{check_mark} CUDA is available - GPU: {torch.cuda.get_device_name(0)}")
                self.device = "cuda"
                self.compute_type = "float16"
            else:
                logger.info(f"{info_mark} CUDA not available, using CPU")
                self.device = "cpu"
                self.compute_type = "float32"
        except Exception as e:
            logger.warning(f"Error checking CUDA: {e}")
            self.device = "cpu"
            self.compute_type = "float32"
    
    def validate_audio_file(self, audio_path: str) -> Path:
        """Validate audio file exists and is supported"""
        audio_file = Path(audio_path)
        
        if not audio_file.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
        if not audio_file.is_file():
            raise ValueError(f"Path is not a file: {audio_path}")
        
        if audio_file.suffix.lower() not in self.SUPPORTED_EXTENSIONS:
            logger.warning(f"File extension {audio_file.suffix} may not be supported. "
                          f"Supported extensions: {', '.join(self.SUPPORTED_EXTENSIONS)}")
        
        # Check file size
        file_size_mb = audio_file.stat().st_size / (1024 * 1024)
        if file_size_mb > self.config["max_file_size_mb"]:
            raise ValueError(f"File too large: {file_size_mb:.1f}MB. "
                           f"Maximum allowed: {self.config['max_file_size_mb']}MB")
        
        logger.info(f"[OK] Audio file validated: {audio_file} ({file_size_mb:.1f}MB)")
        return audio_file
    
    def load_model(self):
        """Load WhisperX model with error handling"""
        if self.model is not None:
            logger.info("Model already loaded")
            return
        
        try:
            logger.info(f"Loading WhisperX model: {self.config['model']} on {self.device}")
            
            import whisperx
            
            # Load model with retry logic
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    self.model = whisperx.load_model(
                        self.config["model"], 
                        self.device, 
                        compute_type=self.compute_type,
                        language=self.config["language"] if not self.config["model"].endswith(".en") else None,
                        vad_options=self.config["vad_parameters"] if self.config["vad_filter"] else None
                    )
                    break
                except Exception as e:
                    if attempt == max_retries - 1:
                        raise TranscriptionError(f"Failed to load model after {max_retries} attempts: {e}")
                    logger.warning(f"Model loading attempt {attempt + 1} failed: {e}. Retrying...")
            
            logger.info("[OK] Model loaded successfully")
            
        except Exception as e:
            raise TranscriptionError(f"Failed to load WhisperX model: {e}")
    
    def load_diarization_model(self):
        """Load speaker diarization model"""
        if not self.config["diarization"]:
            return
        
        if self.diarization_model is not None:
            logger.info("Diarization model already loaded")
            return
        
        try:
            logger.info("Loading speaker diarization model...")
            
            import whisperx
            
            self.diarization_model = whisperx.DiarizationPipeline(
                use_auth_token=self.config["hf_token"],
                device=self.device
            )
            
            logger.info("[OK] Diarization model loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load diarization model: {e}")
            logger.info("Continuing without speaker diarization...")
            self.config["diarization"] = False
    
    def transcribe_audio(self, audio_path: str) -> Dict[str, Any]:
        """Transcribe audio with comprehensive error handling"""
        try:
            logger.info(f"Starting transcription: {audio_path}")
            
            import whisperx
            
            # Get transcription parameters - remove unsupported ones
            transcribe_params = {
                "batch_size": self.config["batch_size"],
                "language": self.config["language"],
            }
            
            # Add optional parameters if supported
            try:
                # Test if temperature is supported
                import inspect
                sig = inspect.signature(self.model.transcribe)
                if 'temperature' in sig.parameters:
                    transcribe_params["temperature"] = self.config["temperature"]
                if 'word_timestamps' in sig.parameters:
                    transcribe_params["word_timestamps"] = self.config["word_timestamps"]
            except Exception as e:
                logger.warning(f"Could not check transcribe parameters: {e}")
            
            # Initial transcription
            result = self.model.transcribe(str(audio_path), **transcribe_params)
            
            if not result.get("segments"):
                logger.warning("No speech detected in audio file")
                return {"segments": [], "language": self.config["language"]}
            
            logger.info(f"[OK] Initial transcription completed: {len(result['segments'])} segments")
            
            # Word-level alignment
            if self.config["word_timestamps"]:
                logger.info("Performing word-level alignment...")
                try:
                    model_a, metadata = whisperx.load_align_model(
                        language_code=result["language"], 
                        device=self.device
                    )
                    
                    result = whisperx.align(
                        result["segments"],
                        model_a,
                        metadata,
                        str(audio_path),
                        self.device,
                        return_char_alignments=False
                    )
                    logger.info("[OK] Word-level alignment completed")
                    
                except Exception as e:
                    logger.warning(f"Word alignment failed: {e}. Continuing without alignment...")
            
            # Speaker diarization
            if self.config["diarization"] and self.diarization_model:
                logger.info("Performing speaker diarization...")
                try:
                    diarize_segments = self.diarization_model(str(audio_path))
                    result = whisperx.assign_speaker_labels(result, diarize_segments)
                    logger.info("[OK] Speaker diarization completed")
                    
                except Exception as e:
                    logger.warning(f"Speaker diarization failed: {e}. Continuing without diarization...")
            
            return result
            
        except Exception as e:
            raise TranscriptionError(f"Transcription failed: {e}")
    
    def save_outputs(self, result: Dict[str, Any], audio_path: str, output_folder: str):
        """Save transcription results in multiple formats"""
        output_path = Path(output_folder)
        output_path.mkdir(parents=True, exist_ok=True)
        
        audio_name = Path(audio_path).stem
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        saved_files = []
        
        try:
            import whisperx
            
            for format_type in self.config["output_formats"]:
                try:
                    if format_type == "txt":
                        # Plain text transcript
                        txt_file = output_path / f"{audio_name}_{timestamp}.txt"
                        with open(txt_file, "w", encoding="utf-8") as f:
                            for segment in result.get("segments", []):
                                speaker = f"[{segment.get('speaker', 'Unknown')}] " if segment.get('speaker') else ""
                                f.write(f"{speaker}{segment['text'].strip()}\n")
                        saved_files.append(txt_file)
                        logger.info(f"[OK] Saved TXT: {txt_file}")
                    
                    elif format_type == "srt":
                        # SRT subtitle format
                        srt_file = output_path / f"{audio_name}_{timestamp}.srt"
                        whisperx.write_srt(result.get("segments", []), str(srt_file))
                        saved_files.append(srt_file)
                        logger.info(f"[OK] Saved SRT: {srt_file}")
                    
                    elif format_type == "vtt":
                        # WebVTT format
                        vtt_file = output_path / f"{audio_name}_{timestamp}.vtt"
                        whisperx.write_vtt(result.get("segments", []), str(vtt_file))
                        saved_files.append(vtt_file)
                        logger.info(f"[OK] Saved VTT: {vtt_file}")
                    
                    elif format_type == "tsv":
                        # Tab-separated values
                        tsv_file = output_path / f"{audio_name}_{timestamp}.tsv"
                        whisperx.write_tsv(result.get("segments", []), str(tsv_file))
                        saved_files.append(tsv_file)
                        logger.info(f"[OK] Saved TSV: {tsv_file}")
                    
                    elif format_type == "json":
                        # JSON format with full metadata
                        json_file = output_path / f"{audio_name}_{timestamp}.json"
                        with open(json_file, "w", encoding="utf-8") as f:
                            json.dump(result, f, indent=2, ensure_ascii=False)
                        saved_files.append(json_file)
                        logger.info(f"[OK] Saved JSON: {json_file}")
                
                except Exception as e:
                    logger.error(f"Failed to save {format_type} format: {e}")
        
        except Exception as e:
            logger.error(f"Error during output saving: {e}")
        
        return saved_files
    
    def transcribe_file(self, audio_path: str, output_folder: Optional[str] = None) -> Dict[str, Any]:
        """Complete transcription pipeline for a single file"""
        try:
            # Validation
            audio_file = self.validate_audio_file(audio_path)
            
            # Setup output folder
            if output_folder is None:
                output_folder = self.config["output_folder"]
            
            # Load models
            self.load_model()
            self.load_diarization_model()
            
            # Transcribe
            result = self.transcribe_audio(str(audio_file))
            
            # Save outputs
            saved_files = self.save_outputs(result, str(audio_file), output_folder)
            
            # Create summary
            summary = {
                "audio_file": str(audio_file),
                "duration": result.get("duration", "unknown"),
                "language": result.get("language", self.config["language"]),
                "segments_count": len(result.get("segments", [])),
                "word_count": sum(len(seg.get("text", "").split()) for seg in result.get("segments", [])),
                "speakers_count": len(set(seg.get("speaker", "Unknown") for seg in result.get("segments", []) if seg.get("speaker"))),
                "saved_files": [str(f) for f in saved_files],
                "timestamp": datetime.now().isoformat()
            }
            
            logger.info(f"[OK] Transcription completed successfully!")
            logger.info(f"  - Segments: {summary['segments_count']}")
            logger.info(f"  - Words: {summary['word_count']}")
            if self.config["diarization"]:
                logger.info(f"  - Speakers: {summary['speakers_count']}")
            logger.info(f"  - Output files: {len(saved_files)}")
            
            return {**result, "summary": summary}
        
        except Exception as e:
            logger.error(f"Transcription failed: {e}")
            logger.error(f"Full traceback:\n{traceback.format_exc()}")
            raise

def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="Robust WhisperX Audio Transcription Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python whisperx_robust.py audio.wav
  python whisperx_robust.py audio.mp3 --model medium --language en --diarization
  python whisperx_robust.py audio.wav --output-folder ./outputs --formats txt srt json
        """
    )
    
    parser.add_argument("audio_file", help="Path to audio file")
    parser.add_argument("--model", default="base", choices=RobustWhisperX.SUPPORTED_MODELS,
                       help="Whisper model to use (default: base)")
    parser.add_argument("--language", default="en", choices=RobustWhisperX.SUPPORTED_LANGUAGES,
                       help="Audio language (default: en)")
    parser.add_argument("--output-folder", default="transcripts",
                       help="Output folder (default: transcripts)")
    parser.add_argument("--formats", nargs="+", default=["txt", "srt"],
                       choices=["txt", "srt", "json", "vtt", "tsv"],
                       help="Output formats (default: txt srt)")
    parser.add_argument("--diarization", action="store_true",
                       help="Enable speaker diarization")
    parser.add_argument("--hf-token", help="Hugging Face token for diarization")
    parser.add_argument("--batch-size", type=int, default=16,
                       help="Batch size for transcription (default: 16)")
    parser.add_argument("--temperature", type=float, default=0.0,
                       help="Sampling temperature (default: 0.0)")
    parser.add_argument("--no-word-timestamps", action="store_true",
                       help="Disable word-level timestamps")
    parser.add_argument("--no-vad", action="store_true",
                       help="Disable voice activity detection")
    parser.add_argument("--check-deps", action="store_true",
                       help="Check dependencies and exit")
    
    return parser.parse_args()

def main():
    """Main function"""
    args = parse_arguments()
    
    # Configuration from arguments
    config = {
        "model": args.model,
        "language": args.language,
        "output_folder": args.output_folder,
        "output_formats": args.formats,
        "diarization": args.diarization,
        "hf_token": args.hf_token,
        "batch_size": args.batch_size,
        "temperature": args.temperature,
        "word_timestamps": not args.no_word_timestamps,
        "vad_filter": not args.no_vad
    }
    
    try:
        # Initialize transcriber
        transcriber = RobustWhisperX(config)
        
        # Check dependencies
        transcriber.check_dependencies()
        
        if args.check_deps:
            logger.info("[OK] All dependencies checked successfully!")
            return
        
        # Run transcription
        result = transcriber.transcribe_file(args.audio_file, args.output_folder)
        
        print("\n" + "="*50)
        print("TRANSCRIPTION COMPLETED SUCCESSFULLY!")
        print("="*50)
        print(f"Audio file: {result['summary']['audio_file']}")
        print(f"Language: {result['summary']['language']}")
        print(f"Segments: {result['summary']['segments_count']}")
        print(f"Words: {result['summary']['word_count']}")
        if config["diarization"]:
            print(f"Speakers: {result['summary']['speakers_count']}")
        print(f"Output files:")
        for file_path in result['summary']['saved_files']:
            print(f"  - {file_path}")
        print("="*50)
        
    except KeyboardInterrupt:
        logger.info("Transcription interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()