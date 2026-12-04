
import os
import io
import csv
import soundfile as sf
import numpy as np

from datasets import load_dataset
from modules.asr import transcribe_audio
from modules.correction import correct_text
from modules.evaluation import evaluate_transcriptions

os.makedirs("uploads", exist_ok=True)
os.makedirs("results", exist_ok=True)

TOTAL_SAMPLES = 50

print("=" * 60)
print("SVARAH BATCH EVALUATION")
print("=" * 60)

dataset = load_dataset(
    "ai4bharat/Svarah",
    split="test",
    streaming=True
)

dataset = dataset.decode(False)

results_list = []
failed_samples = []

for i, sample in enumerate(dataset):

    if i >= TOTAL_SAMPLES:
        break

    try:
        print(f"\nProcessing Sample {i + 1}/{TOTAL_SAMPLES}")

        reference = sample["text"]
        audio = sample["audio_filepath"]

        if isinstance(audio, dict):

            if audio.get("bytes") is not None:
                audio_array, sampling_rate = sf.read(
                    io.BytesIO(audio["bytes"])
                )

            elif audio.get("path") and os.path.isfile(audio["path"]):
                audio_array, sampling_rate = sf.read(
                    audio["path"]
                )

            else:
                raise ValueError("Audio data not available")

        elif isinstance(audio, str):
            audio_array, sampling_rate = sf.read(audio)

        else:
            raise TypeError("Unsupported audio format")

        audio_path = f"uploads/batch_sample_{i + 1}.wav"

        sf.write(audio_path, audio_array, sampling_rate)

        print("Running Whisper ASR...")
        original_text = transcribe_audio(audio_path)

        print("Running contextual correction...")
        corrected_text = correct_text(original_text)

        metrics = evaluate_transcriptions(
            reference,
            original_text,
            corrected_text
        )

        results_list.append({
            "Sample": i + 1,
            "Reference": reference,
            "Original ASR": original_text,
            "Corrected Text": corrected_text,
            "Original WER": metrics["original_wer"],
            "Corrected WER": metrics["corrected_wer"],
            "Original CER": metrics["original_cer"],
            "Corrected CER": metrics["corrected_cer"]
        })

        print("Sample completed successfully!")

    except Exception as e:
        failed_samples.append({
            "Sample": i + 1,
            "Error": str(e)
        })
        print(f"Error: {e}")

if results_list:

    output_file = "results/batch_evaluation.csv"

    with open(output_file, "w", newline="", encoding="utf-8") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=results_list[0].keys()
        )

        writer.writeheader()
        writer.writerows(results_list)

    original_wer = np.mean([
        x["Original WER"] for x in results_list
    ])

    corrected_wer = np.mean([
        x["Corrected WER"] for x in results_list
    ])

    original_cer = np.mean([
        x["Original CER"] for x in results_list
    ])

    corrected_cer = np.mean([
        x["Corrected CER"] for x in results_list
    ])

    print("\n" + "=" * 60)
    print("FINAL EVALUATION SUMMARY")
    print("=" * 60)

    print(f"Successful Samples: {len(results_list)}")
    print(f"Failed Samples: {len(failed_samples)}")

    print(f"\nAverage Original WER: {original_wer * 100:.2f}%")
    print(f"Average Corrected WER: {corrected_wer * 100:.2f}%")

    print(f"\nAverage Original CER: {original_cer * 100:.2f}%")
    print(f"Average Corrected CER: {corrected_cer * 100:.2f}%")

    if failed_samples:
        with open(
            "results/failed_samples.csv",
            "w",
            newline="",
            encoding="utf-8"
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["Sample", "Error"]
            )
            writer.writeheader()
            writer.writerows(failed_samples)

    print(f"\nResults saved to: {output_file}")

else:
    print("\nNo samples were successfully evaluated.")
