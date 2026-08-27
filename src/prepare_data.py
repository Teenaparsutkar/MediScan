import numpy as np

# Load dataset
data = np.load("data/pneumoniamnist.npz")

# Load images
X_train = data["train_images"]
X_val = data["val_images"]
X_test = data["test_images"]

# Load labels
y_train = data["train_labels"].flatten()
y_val = data["val_labels"].flatten()
y_test = data["test_labels"].flatten()

# Normalize pixel values
X_train = X_train.astype("float32") / 255.0
X_val = X_val.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0

# Add channel dimension
X_train = X_train[..., np.newaxis]
X_val = X_val[..., np.newaxis]
X_test = X_test[..., np.newaxis]

print("Training images:", X_train.shape)
print("Training labels:", y_train.shape)

print("Validation images:", X_val.shape)
print("Validation labels:", y_val.shape)

print("Test images:", X_test.shape)
print("Test labels:", y_test.shape)

print("\nPixel range:")
print("Minimum:", X_train.min())
print("Maximum:", X_train.max())