import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import NMF

words = [
    "football", "goal", "player",
    "stock", "market", "inflation",
    "doctor", "hospital", "disease"
]

# Hidden topic definitions
H_true = np.array([
    [8, 7, 6, 0, 0, 0, 0, 0, 0],  # Sports
    [0, 0, 0, 7, 8, 6, 0, 0, 0],  # Finance
    [0, 0, 0, 0, 0, 0, 8, 7, 6],  # Medicine
])

# ==========================================================
# STEP 2: Create Documents
# ==========================================================

W_true = np.array([
    [5, 0, 0],   # Sports article
    [0, 4, 0],   # Finance article
    [0, 0, 6],   # Medical article
    [3, 2, 0],   # Sports + Finance
    [2, 0, 3],   # Sports + Medicine
    [1, 3, 2],   # Mixed
])


V = W_true @ H_true

# Add a little noise to simulate real-world data

np.random.seed(42)

noise = np.random.normal(
    loc=0,
    scale=2,
    size=V.shape
)

V_noisy = np.maximum(V + noise, 0)


# ==========================================================
# STEP 3: Run NMF
# ==========================================================

nmf = NMF(
    n_components=3,
    init="random",
    random_state=42,
    max_iter=1000
)

W = nmf.fit_transform(V_noisy)
H = nmf.components_

# ==========================================================
# STEP 4: Print Discovered Topics
# ==========================================================

print("\nDISCOVERED TOPICS")
print("=" * 50)

for topic_idx, topic in enumerate(H):

    print(f"\nTopic {topic_idx + 1}")

    top_words = np.argsort(topic)[::-1]

    for idx in top_words[:5]:
        print(
            f"{words[idx]:12s} "
            f"{topic[idx]:.2f}"
        )

# ==========================================================
# STEP 5: Reconstruction
# ==========================================================

V_reconstructed = W @ H

error = np.linalg.norm(
    V_noisy - V_reconstructed
)

print("\nReconstruction Error:", round(error, 4))

relative_error = (
    np.linalg.norm(V_noisy - V_reconstructed)
    / np.linalg.norm(V_noisy)
)

print("Relative Error:", relative_error)

# ==========================================================
# STEP 6: Visualization
# ==========================================================

fig, axes = plt.subplots(
    2,
    2,
    figsize=(14, 10)
)

# ----------------------------------------------------------
# Original Data Matrix
# ----------------------------------------------------------

im1 = axes[0, 0].imshow(
    V_noisy,
    aspect='auto'
)

axes[0, 0].set_title(
    "Original Document-Word Matrix (V)"
)

axes[0, 0].set_xlabel("Words")
axes[0, 0].set_ylabel("Documents")

axes[0, 0].set_xticks(
    range(len(words))
)

axes[0, 0].set_xticklabels(
    words,
    rotation=45,
    ha="right"
)

plt.colorbar(
    im1,
    ax=axes[0, 0]
)

# ----------------------------------------------------------
# Document-Topic Matrix W
# ----------------------------------------------------------

im2 = axes[0, 1].imshow(
    W,
    aspect='auto'
)

axes[0, 1].set_title(
    "Document-Topic Matrix (W)"
)

axes[0, 1].set_xlabel("Topics")
axes[0, 1].set_ylabel("Documents")

plt.colorbar(
    im2,
    ax=axes[0, 1]
)

# ----------------------------------------------------------
# Topic-Word Matrix H
# ----------------------------------------------------------

im3 = axes[1, 0].imshow(
    H,
    aspect='auto'
)

axes[1, 0].set_title(
    "Topic-Word Matrix (H)"
)

axes[1, 0].set_xlabel("Words")
axes[1, 0].set_ylabel("Topics")

axes[1, 0].set_xticks(
    range(len(words))
)

axes[1, 0].set_xticklabels(
    words,
    rotation=45,
    ha="right"
)

plt.colorbar(
    im3,
    ax=axes[1, 0]
)

# ----------------------------------------------------------
# Reconstructed Matrix
# ----------------------------------------------------------

im4 = axes[1, 1].imshow(
    V_reconstructed,
    aspect='auto'
)

axes[1, 1].set_title(
    "Reconstructed Matrix (W @ H)"
)

axes[1, 1].set_xlabel("Words")
axes[1, 1].set_ylabel("Documents")

axes[1, 1].set_xticks(
    range(len(words))
)

axes[1, 1].set_xticklabels(
    words,
    rotation=45,
    ha="right"
)

plt.colorbar(
    im4,
    ax=axes[1, 1]
)

plt.tight_layout()
plt.show()


