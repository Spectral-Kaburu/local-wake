import sounddevice as sd
import soundfile as sf
import numpy as np
import logging
from contextlib import nullcontext

MIN_SAMPLES = 12400
_logger = logging.getLogger("local-wake")

def trim_silence_with_vad(audio, sample_rate):
    """Trim silence with Silero VAD; falls back to untrimmed when unavailable."""
    from .vad import load_vad_model, get_speech_timestamps

    _logger.info("Trimming silence using VAD...")
    model = load_vad_model()
    speech_timestamps = get_speech_timestamps(audio[:, 0], sample_rate, model)

    if not speech_timestamps:
        _logger.warning("No speech detected in audio")
        return audio

    start_sample = speech_timestamps[0]['start']
    end_sample = speech_timestamps[-1]['end']

    _logger.info(f"Trimmed audio to [{start_sample/sample_rate:.2f}s, {end_sample/sample_rate:.2f}s]")
    return audio[start_sample:end_sample]

def pad_audio(audio, target_length):
    if len(audio) >= target_length:
        return audio
    
    pad_total = target_length - len(audio)
    pad_left = pad_total // 2
    pad_right = pad_total - pad_left

    _logger.info(f"Padding audio with [{pad_left}, {pad_right}] frames")
    return np.pad(audio, [(pad_left, pad_right), (0, 0)], mode='constant')

def record(output, duration=3, trim_silence=True, stream=None):
    """Record audio and save as WAV file"""
    _logger.info(f"Recording for {duration} seconds...")

    if stream is None:
        cm = sd.InputStream(samplerate=16000, channels=1, dtype=np.float32)
    else:
        cm = nullcontext(stream)

    with cm as stream:
        sample_rate = int(stream.samplerate)
        # sounddevice requires an integer frame count: a fractional --duration
        # (e.g. 2.5) would otherwise raise TypeError inside the CFFI call.
        frames = int(round(duration * sample_rate))
        audio, overflowed = stream.read(frames)
        if overflowed:
            _logger.warning("Audio buffer overflowed")

    if trim_silence:
        try:
            audio = trim_silence_with_vad(audio, sample_rate)
        except Exception as e:  # degrade to untrimmed; a failed trim is not fatal
            _logger.warning(f"Silence trim unavailable ({e}); keeping audio untrimmed")
    else:
        _logger.info("Skipping silence trim (--no-vad)")

    audio = pad_audio(audio, MIN_SAMPLES)
        
    sf.write(output, audio, samplerate=sample_rate)
    _logger.info(f"Saved to {output}")