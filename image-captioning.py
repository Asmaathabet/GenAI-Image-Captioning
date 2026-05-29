
from gtts import gTTS
import torch
import gradio as gr
from PIL import Image
import scipy.io.wavfile as wavfile
# use a pipeline as a high level helper
from transformers import pipeline

device = 'cuda' if torch.cuda.is_available() else 'cpu'



model_path= "../Models/models--Salesforce--blip-image-captioning-large/snapshots/353689b859fcf0523410b1806dace5fb46ecdf41"

# caption_image = pipeline("image-to-text", model="Salesforce/blip-image-captioning-large")

###################################################################################
caption_image = pipeline("image-to-text", model=model_path, device=device)

def generate_audio(text):
    output_file = "output.mp3"

    tts = gTTS(text=text, lang="en")
    tts.save(output_file)

    return output_file

def caption_my_image(pil_image):
    # semantics = caption_image(image=pil_image)[0]['generated_text']
    result = caption_image(pil_image)
    semantics = result[0]["generated_text"]
    return generate_audio(semantics)

demo = gr.Interface(
    caption_my_image,
    inputs=[gr.Image(label="Select Image", type="pil")],
    outputs=[gr.Audio(label="Image Caption", type="filepath")],
    title="Image Captioning",
    description="This application will use to caption the image",
)

demo.launch()
