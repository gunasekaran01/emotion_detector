"""
Web UI for the Tamil speech emotion classifier.

Two ways to give it audio:
    1. Upload  - choose an audio file from your computer
    2. Record  - record live from your microphone

Run:
    python app.py
Then open the link it prints (usually http://127.0.0.1:7860).
"""

import gradio as gr

# Importing predict.py loads XLS-R and the classifier once at start-up.
from predict import predict_emotion

LOW_CONFIDENCE = 0.60


def analyse(audio_path):
    if not audio_path:
        return "Please choose a file or record something first.", None

    try:
        result = predict_emotion(audio_path)
    except Exception as exc:
        return f"Could not process this audio: {exc}", None

    label = result["predicted_class"]
    confidence = result["confidence"]

    summary = f"Predicted emotion: {label}  ({confidence * 100:.1f}% confidence)"
    if confidence < LOW_CONFIDENCE:
        summary += "\nLow confidence - treat this result with caution."

    return summary, result["probabilities"]


with gr.Blocks(title="Tamil Speech Emotion Detector") as demo:
    gr.Markdown(
        "# Tamil Speech Emotion Detector\n"
        "Upload an audio file **or** record live from your microphone, "
        "then press **Analyse**."
    )

    with gr.Tabs():
        with gr.Tab("Choose file"):
            file_input = gr.Audio(
                sources=["upload"],
                type="filepath",
                label="Choose an audio file (wav, mp3, flac, ogg, m4a)",
            )
            file_button = gr.Button("Analyse file", variant="primary")

        with gr.Tab("Live record"):
            mic_input = gr.Audio(
                sources=["microphone"],
                type="filepath",
                label="Click the microphone, speak, then stop",
            )
            mic_button = gr.Button("Analyse recording", variant="primary")

    summary_out = gr.Textbox(label="Result", lines=2)
    probs_out = gr.Label(label="Class probabilities", num_top_classes=7)

    file_button.click(analyse, inputs=file_input, outputs=[summary_out, probs_out])
    mic_button.click(analyse, inputs=mic_input, outputs=[summary_out, probs_out])


if __name__ == "__main__":
    demo.launch()
