import os
import sys
import time
import json
import numpy as np
import sounddevice as sd
import logging
from contextlib import nullcontext

_logger = logging.getLogger("local-wake")

def load_support_set(support_folder, method="embedding"):
    """Load reference wake word files from support folder"""
    from .features import extract_mfcc_features, extract_embedding_features
    
    support = []
    
    for file in os.listdir(support_folder):
        if not file.endswith(".wav"):
            continue
        
        path = os.path.join(support_folder, file)
        _logger.info(f"Loading reference file: {file}")
        
        try:
            if method == "mfcc":
                features = extract_mfcc_features(path=path)
            else:  # embedding
                features = extract_embedding_features(path=path)
            
            if features is not None:
                support.append((file, features))
                _logger.info(f"Features shape: {features.shape}")
        except Exception as e:
            _logger.error(f"Error loading {file}: {e}")
    
    return support

def listen(support_folder, threshold, method="embedding", buffer_size=2.0, slide_size=0.25, 
           confirm_windows=1, use_vad=True, callback=None, stream=None):
    """Real-time wake word detection"""
    from .features import extract_mfcc_features, extract_embedding_features, dtw_cosine_normalized_distance
    from .record import MIN_SAMPLES

    if confirm_windows < 1:
        raise ValueError("confirm_windows must be at least 1")

    sample_rate = 16000 if stream is None else int(stream.samplerate)
    buffer_size_samples = int(buffer_size * sample_rate)
    slide_size_samples = int(slide_size * sample_rate)

    if buffer_size_samples <= 0:
        raise ValueError(f"buffer_size must produce at least 1 sample at {sample_rate} Hz")
    if slide_size_samples <= 0:
        raise ValueError(f"slide_size must produce at least 1 sample at {sample_rate} Hz")
    if method != "mfcc" and buffer_size_samples < MIN_SAMPLES:
        raise ValueError(
            f"buffer_size must produce at least {MIN_SAMPLES} samples for embedding "
            f"features at {sample_rate} Hz (got {buffer_size_samples})"
        )
    
    if callback is None:
        def callback(detection, _):
            print(json.dumps(detection), file=sys.stdout, flush=True)
    
    _logger.info(f"Loading support set using {method} features...")
    support_set = load_support_set(support_folder, method=method)
    
    if not support_set:
        _logger.error("No valid wake word files found in support folder")
        raise ValueError(f"No valid wake word files found in support folder: {support_folder}")
    
    _logger.info(f"Loaded {len(support_set)} reference files")

    if stream is None:
        cm = sd.InputStream(samplerate=16000, channels=1, dtype=np.float32)
    else:
        cm = nullcontext(stream)

    # Lazy VAD import
    vad_model = None
    if use_vad:
        try:
            from .vad import load_vad_model, has_speech
            vad_model = load_vad_model()
        except Exception as e:
            _logger.error(f"Failed to load VAD model: {e}")
            raise

    with cm as stream:
        audio_buffer = np.zeros(buffer_size_samples, dtype=np.float32)
        buffered_samples = 0
        consecutive_matches = 0
        
        _logger.info(f"Starting audio stream (buffer: {buffer_size}s, slide: {slide_size}s)")
        _logger.info(f"Using {method} features with threshold {threshold}")
        _logger.info(f"Confirm windows: {confirm_windows}, VAD: {use_vad}")
        _logger.info("Listening for wake words...")
    
        while True:
            data, overflowed = stream.read(slide_size_samples)
            if overflowed:
                _logger.warning("Audio buffer overflowed")
            
            chunk = data[:, 0]
            chunk_len = len(chunk)
            if chunk_len == 0:
                continue
            
            # In-place shift: move older samples left, write new at end
            if chunk_len >= buffer_size_samples:
                audio_buffer[:] = chunk[-buffer_size_samples:]
                buffered_samples = buffer_size_samples
            else:
                audio_buffer[:-chunk_len] = audio_buffer[chunk_len:]
                audio_buffer[-chunk_len:] = chunk
                buffered_samples = min(buffered_samples + chunk_len, buffer_size_samples)
            
            # Only score when buffer is full
            if buffered_samples < buffer_size_samples:
                continue
            
            # VAD gate: skip if no speech detected
            if use_vad:
                if not has_speech(audio_buffer, sample_rate, vad_model):
                    consecutive_matches = 0
                    continue
            
            try:
                if method == "mfcc":
                    features = extract_mfcc_features(y=audio_buffer, sample_rate=sample_rate)
                else:  # embedding
                    features = extract_embedding_features(y=audio_buffer, sample_rate=sample_rate)
                
                if features is None:
                    consecutive_matches = 0
                    continue
                
            except Exception as e:
                _logger.error(f"Feature extraction failed: {e}")
                consecutive_matches = 0
                continue
            
            timestamp = int(time.time() * 1000)
            window_matched = False
            matched_filename = None
            matched_distance = None
            
            for filename, ref_features in support_set:
                try:
                    distance = dtw_cosine_normalized_distance(features, ref_features)
                    _logger.debug(f"Chunk {timestamp} has similarity {distance:.4f} with '{filename}'")
                    
                    if distance < threshold:
                        window_matched = True
                        matched_filename = filename
                        matched_distance = distance
                        break
                    
                except Exception as e:
                    _logger.error(f"DTW comparison failed for {filename}: {e}")
            
            if window_matched:
                consecutive_matches += 1
                if consecutive_matches >= confirm_windows:
                    detection = {
                        "timestamp": timestamp,
                        "wakeword": matched_filename,
                        "distance": matched_distance
                    }
                    _logger.info(f"Wake word '{matched_filename}' detected with distance {matched_distance:.4f} (confirmed over {confirm_windows} windows)")
                    callback(detection, stream)
                    
                    # Clear buffer and reset state
                    audio_buffer.fill(0)
                    buffered_samples = 0
                    consecutive_matches = 0
            else:
                consecutive_matches = 0
