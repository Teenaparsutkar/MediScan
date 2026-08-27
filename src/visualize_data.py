import numpy as np
import matplotlib.pyplot as plt

# Load dataset
data = np.load("data/pneumoniamnist.npz")

images = data["train_images"]
labels = data["train_labels"].flatten()

# Display 8 sample images
plt.figure(figsize=(12, 6))

for i in range(8):
    plt.subplot(2, 4, i + 1)
    plt.imshow(images[i], cmap="gray")
    plt.title("Pneumonia" if labels[i] == 1 else "Normal")
    plt.axis("off")

plt.tight_layout()
plt.show()