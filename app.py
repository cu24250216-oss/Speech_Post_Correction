
import streamlit as st
import os

from modules.asr import transcribe_audio
from modules.correction import correct_text
from modules.evaluation import evaluate_transcriptions

os.makedirs("uploads", exist_ok=True)

st.set_page_config(
    page_title="Indian English ASR Post-Correction",
    page_icon="🎙️",
    layout="wide"
)

st.title("Speech-to-Text Post-Correction")
st.subheader(
    "Accented Indian English Using Contextual Language Models"
)

st.write("Upload audio or record your voice.")

tab1, tab2 = st.tabs(["Upload Audio", "Record Audio"])

audio_file = None

with tab1:
    uploaded_file = st.file_uploader(
        "Choose audio",
        type=["wav", "mp3", "m4a"]
    )
    if uploaded_file is not None:
        audio_file = uploaded_file

with tab2:
    recorded_file = st.audio_input("Record your voice")
    if recorded_file is not None:
        audio_file = recorded_file

st.divider()

st.subheader("Optional Evaluation")
reference = st.text_area(
    "Reference Transcript (Optional)",
    placeholder="Enter the actual correct transcript only if you want to calculate WER and CER."
)

if audio_file is not None:

    st.audio(audio_file)

    if st.button("Transcribe and Correct", type="primary"):

        file_path = os.path.join(
            "uploads",
            audio_file.name
        )

        with open(file_path, "wb") as f:
            f.write(audio_file.getbuffer())

        try:
            with st.spinner("Recognizing speech..."):
                original_text = transcribe_audio(file_path)

            with st.spinner("Correcting transcription..."):
                corrected_text = correct_text(original_text)

            st.success("Speech processing completed!")

            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Original Whisper Text")
                st.write(original_text)

            with col2:
                st.subheader("Corrected Text")
                st.write(corrected_text)

            st.download_button(
                "Download Corrected Text",
                data=corrected_text,
                file_name="corrected_transcription.txt",
                mime="text/plain"
            )

            if reference.strip():

                results = evaluate_transcriptions(
                    reference.strip(),
                    original_text,
                    corrected_text
                )

                st.divider()
                st.header("Evaluation Results")

                c1, c2 = st.columns(2)

                with c1:
                    st.subheader("Before Correction")
                    st.metric(
                        "WER",
                        f"{results['original_wer'] * 100:.2f}%"
                    )
                    st.metric(
                        "CER",
                        f"{results['original_cer'] * 100:.2f}%"
                    )

                with c2:
                    st.subheader("After Correction")
                    st.metric(
                        "WER",
                        f"{results['corrected_wer'] * 100:.2f}%"
                    )
                    st.metric(
                        "CER",
                        f"{results['corrected_cer'] * 100:.2f}%"
                    )

            else:
                st.info(
                    "Transcription and correction work without a reference. "
                    "Add a reference transcript only when you need WER and CER."
                )

        except Exception as e:
            st.error(f"Error: {e}")

else:
    st.info("Please upload an audio file or record your voice.")
