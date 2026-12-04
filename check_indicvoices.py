
from datasets import get_dataset_config_names

print("Checking IndicVoices dataset...")

try:
    configs = get_dataset_config_names(
        "ai4bharat/IndicVoices"
    )

    print("\nAvailable language configurations:")

    for language in configs:
        print(language)

    print("\nTotal configurations:", len(configs))

    if "english" in [x.lower() for x in configs]:
        print("\nEnglish configuration found!")
    else:
        print("\nNo English configuration found.")
        print("We need another source for Indian-accented English training data.")

except Exception as error:
    print("Dataset check failed:", error)
    print("Check your Hugging Face access and login.")
