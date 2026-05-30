import numpy as np
import matplotlib.pyplot as plt

# ==========================================================
# Generate synthetic dataset
# ==========================================================

np.random.seed(42)

words = [
    "football", "goal", "player",
    "stock", "market", "inflation",
    "doctor", "hospital", "disease"
]

# Hidden topics

H_true = np.array([
    [8, 7, 6, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 7, 8, 6, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 8, 7, 6]
])

# Document-topic mixtures

W_true = np.array([
    [5, 0, 0],
    [0, 4, 0],
    [0, 0, 6],
    [3, 2, 0],
    [2, 0, 3],
    [1, 3, 2]
])

# Observed matrix

V = W_true @ H_true

# Add small noise

noise = np.random.normal(0, 1.0, V.shape)

V = np.maximum(V + noise, 0)

# ==========================================================
# NMF implementation
# ==========================================================

m, n = V.shape
k = 3

# Random initialization

W = np.random.rand(m, k)
H = np.random.rand(k, n)

eps = 1e-10

num_iterations = 5000

errors = []

for iteration in range(num_iterations):

    # Update H

    numerator = W.T @ V
    denominator = W.T @ W @ H + eps

    H *= numerator / denominator

    # Update W

    numerator = V @ H.T
    denominator = W @ H @ H.T + eps

    W *= numerator / denominator

    # Track error

    if iteration % 10 == 0:

        reconstruction = W @ H

        error = np.linalg.norm(
            V - reconstruction,
            ord='fro'
        )

        errors.append(error)

# ==========================================================
# Results
# ==========================================================

print("\nDiscovered Topics")
print("=" * 50)

for topic_idx in range(k):

    print(f"\nTopic {topic_idx + 1}")

    topic = H[topic_idx]

    top_indices = np.argsort(topic)[::-1]

    for idx in top_indices[:5]:

        print(
            f"{words[idx]:12s}"
            f"{topic[idx]:8.3f}"
        )

# ==========================================================
# Reconstruction quality
# ==========================================================

V_hat = W @ H

error = np.linalg.norm(
    V - V_hat,
    ord='fro'
)

relative_error = (
    error /
    np.linalg.norm(V, ord='fro')
)

print("\nFinal Error:", error)
print("Relative Error:", relative_error)

# ==========================================================
# Visualizations
# ==========================================================

fig, axes = plt.subplots(
    1,
    3,
    figsize=(16, 5)
)

# W matrix

im0 = axes[0].imshow(
    W,
    aspect='auto'
)

axes[0].set_title("W (Document × Topic)")
plt.colorbar(im0, ax=axes[0])

# H matrix

im1 = axes[1].imshow(
    H,
    aspect='auto'
)

axes[1].set_title("H (Topic × Word)")

axes[1].set_xticks(
    range(len(words))
)

axes[1].set_xticklabels(
    words,
    rotation=45,
    ha='right'
)

plt.colorbar(im1, ax=axes[1])

# Optimization curve

axes[2].plot(errors)

axes[2].set_title(
    "Optimization Progress"
)

axes[2].set_xlabel(
    "Iteration / 10"
)

axes[2].set_ylabel(
    "Frobenius Error"
)

plt.tight_layout()
plt.show()