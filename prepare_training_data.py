import csv
import os

input_file = "results/batch_evaluation.csv"
output_file = "data/asr_correction_train.csv"

os.makedirs("data", exist_ok=True)

training_data = []

with open(input_file, "r", encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        original_asr = row["Original ASR"].strip()
        reference = row["Reference"].strip()

        # Skip empty or invalid examples
        if original_asr and reference:
            training_data.append({
                "input_text": original_asr,
                "target_text": reference
            })

with open(output_file, "w", encoding="utf-8", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=["input_text", "target_text"]
    )

    writer.writeheader()
    writer.writerows(training_data)

print("Training data prepared successfully!")
print("Total examples:", len(training_data))
print("Saved to:", output_file)