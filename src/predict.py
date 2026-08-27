import sys
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image

# ==============================
# 1. Check command-line argument
# ==============================

if len(sys.argv) != 2:
    print("Usage: python src/predict.py <image_path>")
    sys.exit(1)

image_path = sys.argv[1]

# ==============================
# 2. Load trained model
# ==============================

model = load_model("models/mediscan_pneumonia_cnn.keras")

print("Model loaded successfully!")

# ==============================
# 3. Load and preprocess image
# ==============================

try:
    image = Image.open(image_path).convert("L")
except Exception as e:
    print(f"Error loading image: {e}")
    sys.exit(1)

image = image.resize((28, 28))

image_array = np.array(image).astype("float32") / 255.0

# Add channel and batch dimensions
image_array = np.expand_dims(image_array, axis=-1)
image_array = np.expand_dims(image_array, axis=0)

# ==============================
# 4. Make prediction
# ==============================

prediction = model.predict(image_array, verbose=0)

probability = float(prediction[0][0])

# ==============================
# 5. Display result
# ==============================

print("\n" + "=" * 45)
print("           MEDISCAN PREDICTION")
print("=" * 45)

if probability >= 0.5:
    result = "PNEUMONIA"
    confidence = probability * 100
else:
    result = "NORMAL"
    confidence = (1 - probability) * 100

print(f"Prediction : {result}")
print(f"Confidence : {confidence:.2f}%")

print("=" * 45)
print("\nNote: This prediction is for project demonstration")
print("and should not be used as a medical diagnosis.")