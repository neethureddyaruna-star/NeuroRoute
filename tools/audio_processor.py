
from pathlib import Path
import wave
import mlx_whisper


def process_audio(file_path):
    """
    Reads basic information from a WAV audio file.
    """

    path = Path(file_path)

    if not path.exists():
        return {
            "success": False,
            "error": f"Audio file not found: {file_path}"
        }

    try:
        with wave.open(str(path), "rb") as audio:
            audio_info = {
                "filename": path.name,
                "channels": audio.getnchannels(),
                "sample_width": audio.getsampwidth(),
                "sample_rate": audio.getframerate(),
                "frames": audio.getnframes(),
                "duration_seconds": round(
                    audio.getnframes() / audio.getframerate(), 2
                ),
                "size_bytes": path.stat().st_size
            }

            return {
                "success": True,
                "audio_info": audio_info
            }

    except Exception as error:
        return {
            "success": False,
            "error": f"Unable to process audio: {error}"
        }


def transcribe_audio(file_path):
    """
    Converts speech in an audio file into text using MLX Whisper.
    """

    path = Path(file_path)

    if not path.exists():
        return {
            "success": False,
            "error": f"Audio file not found: {file_path}"
        }

    try:
        result = mlx_whisper.transcribe(
            str(path),
            path_or_hf_repo="mlx-community/whisper-tiny-mlx"
        )

        return {
            "success": True,
            "transcription": result["text"].strip()
        }

    except Exception as error:
        return {
            "success": False,
            "error": f"Transcription failed: {error}"
        }
 