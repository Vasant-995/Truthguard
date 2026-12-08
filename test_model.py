
print("STEP 1: Starting model test...", flush=True)

from transformers import pipeline

print("STEP 2: Transformers imported.", flush=True)

print("STEP 3: Loading AI detection model...", flush=True)

detector = pipeline(
    "image-classification",
    model="Organika/sdxl-detector",
    device=-1
)

print("STEP 4: Model loaded successfully!", flush=True)

from PIL import Image

image = Image.open("cat.jpg").convert("RGB")

print("STEP 5: Analysing image...", flush=True)

result = detector(image)

print("FINAL RESULT:", result, flush=True)
