from transformers import pipeline
import gradio as gr

# Load summarization model
summarizer = pipeline(
    "summarization",
    model="sshleifer/distilbart-cnn-12-6"
)

# Summarization function
def summarize_article(article, max_len, min_len):

    if not article.strip():
        return "Please enter an article."

    article = article[:3000]

    summary = summarizer(
        article,
        max_length=max_len,
        min_length=min_len,
        do_sample=False
    )

    return summary[0]["summary_text"]


# Gradio Interface
interface = gr.Interface(
    fn=summarize_article,

    inputs=[
        gr.Textbox(
            lines=15,
            placeholder="Paste your article here...",
            label="Input Article"
        ),

        gr.Slider(
            minimum=50,
            maximum=300,
            value=120,
            step=10,
            label="Maximum Summary Length"
        ),

        gr.Slider(
            minimum=20,
            maximum=100,
            value=40,
            step=5,
            label="Minimum Summary Length"
        )
    ],

    outputs=gr.Textbox(
        lines=8,
        label="Generated Summary"
    ),

    title="AI Article Summarizer",

    description="Summarize long articles using Hugging Face Transformers and Gradio."
)

# Launch app
interface.launch()