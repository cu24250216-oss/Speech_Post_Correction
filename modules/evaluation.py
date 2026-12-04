
from jiwer import wer, cer


def evaluate_transcriptions(reference, original, corrected):

    print("\n========== ASR EVALUATION ==========")

    # Original Whisper evaluation
    original_wer = wer(reference, original)
    original_cer = cer(reference, original)

    # Corrected text evaluation
    corrected_wer = wer(reference, corrected)
    corrected_cer = cer(reference, corrected)

    print("\nOriginal Whisper Results:")
    print("WER:", round(original_wer, 4))
    print("CER:", round(original_cer, 4))

    print("\nPost-Correction Results:")
    print("WER:", round(corrected_wer, 4))
    print("CER:", round(corrected_cer, 4))

    print("\nImprovement:")
    print("WER improvement:",
          round((original_wer - corrected_wer) * 100, 2), "% points")

    print("CER improvement:",
          round((original_cer - corrected_cer) * 100, 2), "% points")

    return {
        "original_wer": original_wer,
        "original_cer": original_cer,
        "corrected_wer": corrected_wer,
        "corrected_cer": corrected_cer
    }
