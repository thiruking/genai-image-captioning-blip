## Prototype Development for Image Captioning Using the BLIP Model and Gradio Framework

**Name:** THIRUMALAI K  
**Reg No:** 212224240176  

### AIM:
To design and deploy a prototype application for image captioning by utilizing the BLIP image-captioning model and integrating it with the Gradio UI framework for user interaction and evaluation.

### PROBLEM STATEMENT:
Manual generation of descriptive captions for large volumes of images is time-consuming and inconsistent, especially for accessibility tools, content indexing, and automated media tagging. There is a need for an automated multimodal system that accepts an image (via URL or user upload), processes its visual features using a pre-trained vision-language model (BLIP), and displays an accurate natural-language caption through an interactive web interface.

### DESIGN STEPS:

#### STEP 1: Environment Setup and Authentication
Import the required libraries (`os`, `io`, `base64`, `requests`, `PIL.Image`, `IPython.display`, and `getpass`), and securely prompt for the Hugging Face access token (`hf_api_key`) using `getpass()` so credentials remain masked.

#### STEP 2: BLIP Model Loading and Image Captioning Helper
Load the pre-trained `Salesforce/blip-image-captioning-base` processor and conditional generation model (`BlipProcessor` and `BlipForConditionalGeneration`). Implement `get_completion()` to accept either an image URL, a base64-encoded image string, or a PIL image, preprocess it into tensors, generate caption tokens, and decode the resulting caption text.

#### STEP 3: Gradio Interface Construction and Deployment
Implement `image_to_base64_str()` to convert uploaded PIL images to base64 strings and `captioner()` to invoke `get_completion()` and extract the `generated_text`. Build and launch the `gr.Interface` web application with a `gr.Image` input component, `gr.Textbox` output component, and `share=True` for interactive testing.

### PROGRAM:

```python
import os
import io
import base64
import requests
import IPython.display
from PIL import Image
from getpass import getpass
from transformers import BlipProcessor, BlipForConditionalGeneration
import gradio as gr

# Step 1: Securely read Hugging Face API key
hf_api_key = getpass("Enter HF API Key: ")
ENDPOINT_URL = "https://router.huggingface.co/hf-inference/models/Salesforce/blip-image-captioning-base"

# Step 2: Load BLIP processor and model
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base", token=hf_api_key)
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base", token=hf_api_key)


def get_completion(inputs, parameters=None, ENDPOINT_URL=ENDPOINT_URL):
    if isinstance(inputs, str):
        if inputs.startswith("http://") or inputs.startswith("https://"):
            image = Image.open(requests.get(inputs, stream=True, timeout=30).raw).convert("RGB")
        else:
            image = Image.open(io.BytesIO(base64.b64decode(inputs))).convert("RGB")
    else:
        image = inputs.convert("RGB")
    model_inputs = processor(images=image, return_tensors="pt")
    output_ids = model.generate(**model_inputs, max_new_tokens=50)
    caption = processor.decode(output_ids[0], skip_special_tokens=True)
    return [{"generated_text": caption}]


# Step 3: Test caption generation on a sample image URL
image_url = "https://free-images.com/lg/9e46/white_bengal_tiger_tiger_0.jpg"
IPython.display.display(IPython.display.Image(url=image_url))
print(get_completion(image_url))


# Step 4: Build and launch the Gradio interface
def image_to_base64_str(pil_image):
    byte_arr = io.BytesIO()
    pil_image.save(byte_arr, format='PNG')
    byte_arr = byte_arr.getvalue()
    return str(base64.b64encode(byte_arr).decode('utf-8'))


def captioner(image):
    base64_image = image_to_base64_str(image)
    result = get_completion(base64_image)
    return result[0]['generated_text']


gr.close_all()
demo = gr.Interface(
    fn=captioner,
    inputs=[gr.Image(label="Upload image", type="pil")],
    outputs=[gr.Textbox(label="Caption")],
    title="Image Captioning with BLIP",
    description="Caption any image using the BLIP model",
    flagging_mode="never"
)

demo.launch(share=True)
```

### OUTPUT:

**Model Prediction Output (Sample URL):**
```text
Input Image URL: https://free-images.com/lg/9e46/white_bengal_tiger_tiger_0.jpg

[{'generated_text': 'a white tiger laying on the ground'}]
```

**Gradio Interface Output:**
```text
Colab notebook detected. To show errors in colab notebook, set debug=True in launch()
* Running on public URL: https://8c0b158ff6e8c0d480.gradio.live
```
- Uploaded an image in the Gradio UI (`Image Captioning with BLIP`) and received an accurate descriptive caption in the **Caption** textbox.

### RESULT:
Thus, the Image Captioning prototype using the `Salesforce/blip-image-captioning-base` BLIP model and Gradio framework (`EX06_GENAI.ipynb`) was successfully designed, executed, and verified. The application accurately generates natural-language captions for both image URLs and user-uploaded images.
