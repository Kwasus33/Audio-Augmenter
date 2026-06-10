from audio_processing import load_audio_files, prepare_for_rust, restore_shape, save_audio_files
import audio_augment

from pathlib import Path
import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Tool for audio files augmentation - supported formats [wav, ogg, aiff, flac]")
    parser.add_argument(
        "input_dir",
        type=Path,
        help="Path to directory with audio files to augment",
    )
    parser.add_argument(
        "output_dir",
        type=Path,
        help="Path to directory where augmented audio files will be saved",
    )
    args = parser.parse_args()

    if not args.input_dir.is_dir():
        print(f"Error: {args.input_dir} is not a directory. Please try again")
        return

    print("Data procesing")
    audio_list = load_audio_files(args.input_dir)
    print(f"Loaded {len(audio_list)} audio files\n")
    if not audio_list:
        return

    print("Transforming audio files to Rust readable format")
    rust_input = prepare_for_rust(audio_list)

    print("Multithreaded audio files augmentation")
    augmented_raw = audio_augment.augment_batch(rust_input)
    print(f"Augmentations made fot {len(augmented_raw)} files\n")

    restored = restore_shape(augmented_raw, audio_list)
    save_audio_files(restored, args.output_dir)


if __name__ == "__main__":
    main()
