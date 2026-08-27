from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
import os
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model

app = Flask(__name__)

# Paths
MODEL_PATH = "models/mediscan_pneumonia_cnn.keras"
UPLOAD_FOLDER = "static/uploads"

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Load model
model = load_model(MODEL_PATH)

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    confidence = None
    image_path = None

    if request.method == "POST":
        if "xray" not in request.files:
            return render_template(
                "index.html",
                error="Please select an X-ray image."
            )

        file = request.files["xray"]

        if file.filename == "":
            return render_template(
                "index.html",
                error="Please select an X-ray image."
            )

        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(filepath)

        # Load and preprocess image
        image = Image.open(filepath).convert("L")
        image = image.resize((28, 28))

        image_array = np.array(image) / 255.0
        image_array = image_array.reshape(1, 28, 28, 1)

        # Prediction
        probability = float(model.predict(image_array, verbose=0)[0][0])

        if probability >= 0.5:
            prediction = "PNEUMONIA"
            confidence = probability * 100
        else:
            prediction = "NORMAL"
            confidence = (1 - probability) * 100

        image_path = filepath.replace("\\", "/")

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        image_path=image_path
    )


if __name__ == "__main__":
    app.run(debug=True)