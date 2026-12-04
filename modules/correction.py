
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

_tokenizer = None
_model = None

# Locate fine-tuned model folder
MODEL_PATH = Path(__file__).resolve().parent.parent / "t5_indian_english"


def load_corrector():
    global _tokenizer, _model

    if _tokenizer is None or _model is None:

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Fine-tuned model not found: {MODEL_PATH}"
            )

        model_name = str(MODEL_PATH)

        _tokenizer = AutoTokenizer.from_pretrained(model_name)

        _model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

        device = "cuda" if torch.cuda.is_available() else "cpu"

        _model.to(device)
        _model.eval()

        print("Fine-tuned Indian English T5 model loaded!")

    return _tokenizer, _model


def correct_text(text):

    if not text or not text.strip():
        return text

    tokenizer, model = load_corrector()

    device = next(model.parameters()).device

    inputs = tokenizer(
        "correct Indian English ASR: " + text.strip(),
        return_tensors="pt",
        max_length=256,
        truncation=True
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            num_beams=4,
            do_sample=False
        )

    corrected = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    ).strip()

    return corrected if corrected else text
