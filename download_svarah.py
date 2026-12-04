
import os
import io
import soundfile as sf
import numpy as np
from datasets import load_dataset

# Create uploads folder
os.makedirs("uploads", exist_ok=True)

print("=" * 50)
print("SVARAH DATASET LOADING")
print("=" * 50)

try:
    # Load Svarah test dataset
    print("\nLoading Svarah dataset...")

    dataset = load_dataset(
        "ai4bharat/Svarah",
        split="test",
        streaming=True
    )

    # Disable automatic audio decoding
    dataset = dataset.decode(False)

    print("Dataset loaded successfully!")

    # Get second sample
    samples = iter(dataset)

    next(samples)  # Skip first sample
    sample = next(samples)

    # Get audio information
    audio = sample["audio_filepath"]

    print("\nAudio information:", type(audio))

    # Extract audio
    if isinstance(audio, dict):

        audio_bytes = audio.get("bytes")
        audio_path = audio.get("path")

        if audio_bytes is not None:
            audio_array, sampling_rate = sf.read(
                io.BytesIO(audio_bytes)
            )

        elif audio_path and os.path.isfile(audio_path):
            audio_array, sampling_rate = sf.read(audio_path)

        else:
            raise ValueError(
                f"Audio bytes or accessible local path not found: {audio_path}"
            )

    elif isinstance(audio, (str, os.PathLike)):
        audio_array, sampling_rate = sf.read(audio)

    else:
        raise TypeError(
            f"Unsupported audio format: {type(audio)}"
        )

    # Save second audio sample
    output_path = "uploads/test2.wav"

    sf.write(
        output_path,
        np.asarray(audio_array),
        sampling_rate,
        format="WAV"
    )

    # Display reference transcript
    original_text = sample["text"]

    print("\nSecond audio saved successfully:", output_path)

    print("\nReference Transcript:")
    print(original_text)

    print("\nAvailable columns:", list(sample.keys()))

    print("\nSampling Rate:", sampling_rate)

    print(
        "Audio Duration:",
        len(audio_array) / sampling_rate,
        "seconds"
    )

    print("\nSVARAH SECOND AUDIO EXTRACTION SUCCESSFUL!")

except StopIteration:
    print("\nERROR: Dataset does not contain a second sample.")

except Exception as e:
    print("\nERROR OCCURRED:")
    print(type(e).__name__, str(e))
 