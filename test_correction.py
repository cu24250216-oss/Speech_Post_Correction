from modules.correction import correct_text

original = "मेरा नाम नाम राहुल है और मैं स्कूल जाता जाती हूँ।"

corrected = correct_text(original)

print("\nOriginal Hindi Text:")
print(original)

print("\nCorrected Hindi Text:")
print(corrected)