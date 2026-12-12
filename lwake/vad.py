"""VAD wrapper for Silero VAD with caching."""
import logging
import numpy as np

_logger = logging.getLogger("local-wake")

# Model cache
_vad_model = None


def load_vad_model():
    """Load and cache Silero VAD model."""
    global _vad_model
    if _vad_model is not None:
        return _vad_model
    
    _logger.info("Loading Silero VAD model...")
    try:
        from silero_vad import load_silero_vad
        _vad_model = load_silero_vad(onnx=True)
        _logger.info("Silero VAD model loaded")
    except Exception as e:
        _logger.error(f"Failed to load Silero VAD: {e}")
        raise
    return _vad_model


def get_speech_timestamps(audio: np.ndarray, sample_rate: int, vad_model, **kwargs) -> list:
    """Get speech timestamps from audio using Silero VAD."""
    from silero_vad import get_speech_timestamps
    # Ensure audio is float32
    if audio.dtype != np.float32:
        audio = audio.astype(np.float32)
    # Silero expects 1D or 2D (batch, samples)
    if audio.ndim == 1:
        audio = audio[None, :]
    return get_speech_timestamps(audio, vad_model, sampling_rate=sample_rate, **kwargs)


def has_speech(audio: np.ndarray, sample_rate: int, vad_model=None, 
               threshold: float = 0.25, min_speech_duration_ms: int = 100) -> bool:
    """Check if audio contains speech using Silero VAD.
    
    Args:
        audio: Audio array (1D or 2D)
        sample_rate: Sample rate (must be 16000 for Silero)
        vad_model: Pre-loaded VAD model (optional, will load if not provided)
        threshold: Speech probability threshold
        min_speech_duration_ms: Minimum speech duration in milliseconds
    """
    if vad_model is None:
        vad_model = load_vad_model()
    
    timestamps = get_speech_timestamps(audio, sample_rate, vad_model,
                                        threshold=threshold,
                                        min_speech_duration_ms=min_speech_duration_ms)
    return len(timestamps) > 0


def trim_silence_with_vad(audio: np.ndarray, sample_rate: int = 16000, 
                           vad_model=None, **kwargs) -> np.ndarray:
    """Trim silence from audio using Silero VAD (preserves original function)."""
    timestamps = get_speech_timestamps(audio, sample_rate, vad_model or load_vad_model(), **kwargs)
    if not timestamps:
        return audio
    
    # Convert timestamps to samples
    start_sample = timestamps[0]['start']
    end_sample = timestamps[-1]['end']
    return audio[start_sample:end_sample]
