"""VAD wrapper for Silero VAD with caching.

Prefers the upstream `silero_vad` package and falls back to the torch-free
`lwake.vad_onnx` port when torch is unavailable (silero_vad imports torch at
module scope, so the package is unusable without it).
"""
import logging
import numpy as np

_logger = logging.getLogger("local-wake")

# Model cache
_vad_model = None
_onnx_fallback = False


def load_vad_model():
    """Load and cache Silero VAD model."""
    global _vad_model, _onnx_fallback
    if _vad_model is not None:
        return _vad_model

    _logger.info("Loading Silero VAD model...")
    try:
        from silero_vad import load_silero_vad
        _vad_model = load_silero_vad(onnx=True)
        _logger.info("Silero VAD model loaded")
    except Exception as e:
        _logger.warning(f"Upstream Silero VAD unavailable ({e}); using torch-free ONNX port")
        from .vad_onnx import load_vad_model as load_onnx_model

        _vad_model = load_onnx_model()
        _onnx_fallback = True
        _logger.info("Silero VAD model loaded (torch-free ONNX port)")
    return _vad_model


def using_onnx_fallback() -> bool:
    """True when the torch-free ONNX port is the loaded backend."""
    load_vad_model()
    return _onnx_fallback


def get_speech_timestamps(audio: np.ndarray, sample_rate: int, vad_model=None, **kwargs) -> list:
    """Get speech timestamps from audio using Silero VAD.

    The torch-free ONNX port exposes a different call signature than upstream,
    so the backend is chosen from the model object itself rather than a module
    flag (a passed-in model may come from either backend).
    """
    from .vad_onnx import VADModel

    if vad_model is None:
        # Resolve first: a caller that never loaded a backend still gets the one
        # this environment can actually run.
        vad_model = load_vad_model()

    if isinstance(vad_model, VADModel):
        from .vad_onnx import get_speech_timestamps as onnx_timestamps

        return onnx_timestamps(np.asarray(audio, dtype=np.float32).reshape(-1),
                               sampling_rate=sample_rate, **kwargs)

    from silero_vad import get_speech_timestamps

    if audio.dtype != np.float32:
        audio = audio.astype(np.float32)
    if audio.ndim == 1:
        audio = audio[None, :]
    return get_speech_timestamps(audio, vad_model,
                                 sampling_rate=sample_rate, **kwargs)


def has_speech(audio: np.ndarray, sample_rate: int, vad_model=None,
               threshold: float = 0.5, min_speech_duration_ms: int = 100) -> bool:
    """Check if audio contains speech using Silero VAD.

    Args:
        audio: Audio array (1D or 2D)
        sample_rate: Sample rate (must be 16000 for the ONNX port)
        vad_model: Pre-loaded VAD model (optional, will load if not provided)
        threshold: Speech probability threshold (0.5, Silero's default)
        min_speech_duration_ms: Minimum speech duration in milliseconds
    """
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
