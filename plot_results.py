
import pandas as pd
import matplotlib.pyplot as plt
import os

# Load evaluation results
df = pd.read_csv("results/batch_evaluation.csv")

# Create results folder if needed
os.makedirs("results", exist_ok=True)

# ---------------- WER GRAPH ----------------
plt.figure(figsize=(10, 5))

plt.plot(
    df["Sample"],
    df["Original WER"],
    marker="o",
    label="Original Whisper WER"
)

plt.plot(
    df["Sample"],
    df["Corrected WER"],
    marker="s",
    label="Post-Correction WER"
)

plt.title("Original Whisper vs Post-Correction WER")
plt.xlabel("Sample Number")
plt.ylabel("Word Error Rate")
plt.xticks(df["Sample"])
plt.legend()
plt.grid(True)

plt.savefig("results/wer_comparison.png", dpi=300)
plt.show()

# ---------------- CER GRAPH ----------------
plt.figure(figsize=(10, 5))

plt.plot(
    df["Sample"],
    df["Original CER"],
    marker="o",
    label="Original Whisper CER"
)

plt.plot(
    df["Sample"],
    df["Corrected CER"],
    marker="s",
    label="Post-Correction CER"
)

plt.title("Original Whisper vs Post-Correction CER")
plt.xlabel("Sample Number")
plt.ylabel("Character Error Rate")
plt.xticks(df["Sample"])
plt.legend()
plt.grid(True)

plt.savefig("results/cer_comparison.png", dpi=300)
plt.show()

print("Graphs generated successfully!")
print("Saved: results/wer_comparison.png")
print("Saved: results/cer_comparison.png")
