from pathlib import Path
import sys

import numpy as np
import soundfile as sf

import audio_augment


SUPPORTED = {".wav", ".flac", ".ogg", ".aiff"}


def load_audio_files(input_dir: Path) -> list[tuple[str, np.ndarray, int]]:
    files = [file for file in input_dir.iterdir() if file.suffix.lower() in SUPPORTED]
    loaded = []
    if files:
        for path in files:
            try:
                data, samplerate = sf.read(str(path), dtype="float32")
                loaded.append((path.name, data, samplerate))
                print(f"Loaded: {path.name}  shape={data.shape}  sample_rate={samplerate}")
            except Exception as e:
                print(f"Exception while loading - {path.name} skipped: {e}")
                continue
    else:
        print(f"No audio files found in: {input_dir}")
    return loaded


def prepare_for_rust(audio_list: list[tuple[str, np.ndarray, int]]) -> list[list[float]]:
    """
    Flattening audio files for Rust to Vec<f32>.
    Stereo (N, 2) transformed into [L, R, L, R, ...]
    Mono (N,) left as is
    """
    result = []
    for _, data, _ in audio_list:
        flat = data.flatten().tolist()
        result.append(flat)
    return result


def restore_shape(
    augmented: list[list[float]],
    originals: list[tuple[str, np.ndarray, int]],
) -> list[tuple[str, np.ndarray, int]]:
    """
    Augmented data is saved in flat vectors
    Function restores proper audio file shape 'channel-wise'
    """
    restored = []
    for aug_flat, (name, orig_data, sr) in zip(augmented, originals):
        arr = np.array(aug_flat, dtype=np.float32)

        if orig_data.ndim == 2:
            channels = orig_data.shape[1]
            trim = len(arr) - (len(arr) % channels)
            arr = arr[:trim].reshape(-1, channels)

        restored.append((name, arr, sr))
    return restored


def save_audio_files(
    audio_list: list[tuple[str, np.ndarray, int]],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, data, sr in audio_list:
        stem = Path(name).stem
        out_path = output_dir / f"{stem}_aug.wav"
        sf.write(str(out_path), data, sr)
        print(f"Saved augmented audio files to - {out_path}")
