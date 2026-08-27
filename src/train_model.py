import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

# =========================
# 1. Load Dataset
# =========================

data = np.load("data/pneumoniamnist.npz")

X_train = data["train_images"].astype("float32") / 255.0
X_val = data["val_images"].astype("float32") / 255.0
X_test = data["test_images"].astype("float32") / 255.0

y_train = data["train_labels"].flatten()
y_val = data["val_labels"].flatten()
y_test = data["test_labels"].flatten()

# Add grayscale channel
X_train = X_train[..., np.newaxis]
X_val = X_val[..., np.newaxis]
X_test = X_test[..., np.newaxis]

print("Data loaded successfully!")
print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)


# =========================
# 2. Calculate Class Weights
# =========================

classes = np.unique(y_train)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = dict(zip(classes, weights))

print("\nClass weights:")
print(class_weights)


# =========================
# 3. Build CNN Model
# =========================

model = tf.keras.Sequential([
    
    tf.keras.layers.Input(shape=(28, 28, 1)),

    tf.keras.layers.Conv2D(
        32,
        (3, 3),
        activation="relu"
    ),

    tf.keras.layers.MaxPooling2D(
        (2, 2)
    ),

    tf.keras.layers.Conv2D(
        64,
        (3, 3),
        activation="relu"
    ),

    tf.keras.layers.MaxPooling2D(
        (2, 2)
    ),

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(
        128,
        activation="relu"
    ),

    tf.keras.layers.Dropout(0.5),

    tf.keras.layers.Dense(
        1,
        activation="sigmoid"
    )
])


# =========================
# 4. Compile Model
# =========================

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall")
    ]
)


# =========================
# 5. Display Model
# =========================

model.summary()


# =========================
# 6. Train Model
# =========================

print("\nStarting training...\n")

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=15,
    batch_size=32,
    class_weight=class_weights,
    verbose=1
)


# =========================
# 7. Evaluate on Test Data
# =========================

print("\nEvaluating model on test data...\n")

results = model.evaluate(
    X_test,
    y_test,
    verbose=1
)

print("\nTest Results:")

for name, value in zip(model.metrics_names, results):
    print(f"{name}: {value:.4f}")


# =========================
# 8. Save Model
# =========================

model.save("models/mediscan_pneumonia_cnn.keras")

print("\nModel saved successfully!")
print("Location: models/mediscan_pneumonia_cnn.keras")