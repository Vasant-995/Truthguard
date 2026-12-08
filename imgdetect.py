from transformers import pipeline
from PIL import Image

# Load AI image detection model
MODEL_NAME = "Organika/sdxl-detector"

detector = pipeline(
    "image-classification",
    model=MODEL_NAME
)


def detect_ai_image(image):
    """
    Detect whether an image is likely AI-generated
    or likely real.
    """

    results = detector(image)

    return results