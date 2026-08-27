import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from sklearn.metrics import roc_curve, auc

# ==============================
# 1. Load trained model
# ==============================

model = load_model("models/mediscan_pneumonia_cnn.keras")

print("Model loaded successfully!")

# ==============================
# 2. Load test dataset
# ==============================

data = np.load("data/pneumoniamnist.npz")

X_test = data["test_images"]
y_test = data["test_labels"].flatten()

# Normalize images
X_test = X_test.astype("float32") / 255.0

# Add channel dimension if required
if len(X_test.shape) == 3:
    X_test = np.expand_dims(X_test, axis=-1)

print("Test images:", X_test.shape)
print("Test labels:", y_test.shape)

# ==============================
# 3. Get model predictions
# ==============================

y_probability = model.predict(X_test).ravel()

# ==============================
# 4. Calculate ROC curve
# ==============================

fpr, tpr, thresholds = roc_curve(y_test, y_probability)

roc_auc = auc(fpr, tpr)

print("\n" + "=" * 50)
print("MEDISCAN - ROC CURVE")
print("=" * 50)
print(f"ROC-AUC Score: {roc_auc:.4f}")

# ==============================
# 5. Plot ROC curve
# ==============================

plt.figure(figsize=(8, 6))

plt.plot(
    fpr,
    tpr,
    linewidth=2,
    label=f"MediScan (AUC = {roc_auc:.4f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    linewidth=1.5,
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("MediScan - ROC Curve")

plt.legend(loc="lower right")
plt.grid(alpha=0.3)

# ==============================
# 6. Save ROC curve
# ==============================

plt.savefig(
    "models/roc_curve.png",
    dpi=300,
    bbox_inches="tight"
)

print("\nROC curve saved successfully!")
print("Location: models/roc_curve.png")

plt.show()