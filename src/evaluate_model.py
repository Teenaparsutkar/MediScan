import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

# Load test data
data = np.load("data/pneumoniamnist.npz")

test_images = data["test_images"]
test_labels = data["test_labels"].flatten()

# Normalize images
test_images = test_images.astype("float32") / 255.0

# Load trained model
model = tf.keras.models.load_model(
    "models/mediscan_pneumonia_cnn.keras"
)

print("Model loaded successfully!")

# Make predictions
predictions = model.predict(test_images)

# Convert probabilities to class predictions
predicted_labels = (predictions >= 0.5).astype(int).flatten()

# --------------------------------------------------
# Classification Report
# --------------------------------------------------

print("\n" + "=" * 60)
print("MEDISCAN - CLASSIFICATION REPORT")
print("=" * 60)

report = classification_report(
    test_labels,
    predicted_labels,
    target_names=["Normal", "Pneumonia"],
    digits=4
)

print(report)

# --------------------------------------------------
# Confusion Matrix
# --------------------------------------------------

cm = confusion_matrix(test_labels, predicted_labels)

print("Confusion Matrix:")
print(cm)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Normal", "Pneumonia"]
)

disp.plot(cmap="Blues")
plt.title("MediScan - Pneumonia Detection Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.tight_layout()

plt.savefig(
    "models/confusion_matrix.png",
    dpi=300
)

plt.show()

print("\nConfusion matrix saved successfully!")
print("Location: models/confusion_matrix.png")