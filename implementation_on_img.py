import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from sklearn.decomposition import NMF
from PIL import Image

# --------------------------------------------------
# Load image
# --------------------------------------------------

img = Image.open("sample.jpeg")

img = img.convert("L")
img = img.resize((256, 256))

V = np.array(img).astype(float)

# --------------------------------------------------
# Initial NMF
# --------------------------------------------------

initial_components = 5

nmf = NMF(
    n_components=initial_components,
    init="random",
    random_state=42,
    max_iter=1000
)

W = nmf.fit_transform(V)
H = nmf.components_

reconstructed = W @ H

# --------------------------------------------------
# Figure Layout
# --------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(12, 6))

plt.subplots_adjust(bottom=0.25)

original_ax = axes[0]
recon_ax = axes[1]

original_ax.set_title("Original Image")
original_ax.imshow(V, cmap="gray")
original_ax.axis("off")

recon_img = recon_ax.imshow(
    reconstructed,
    cmap="gray"
)

recon_ax.set_title(
    f"NMF Reconstruction ({initial_components} Components)"
)

recon_ax.axis("off")

# --------------------------------------------------
# Slider
# --------------------------------------------------

slider_ax = plt.axes([0.2, 0.08, 0.6, 0.03])

component_slider = Slider(
    ax=slider_ax,
    label="n_components",
    valmin=1,
    valmax=100,
    valinit=initial_components,
    valstep=1
)

# --------------------------------------------------
# Update Function
# --------------------------------------------------

def update(val):

    k = int(component_slider.val)

    nmf = NMF(
        n_components=k,
        init="random",
        random_state=42,
        max_iter=1000
    )

    W = nmf.fit_transform(V)
    H = nmf.components_

    reconstructed = W @ H

    recon_img.set_data(reconstructed)

    error = np.linalg.norm(V - reconstructed)

    recon_ax.set_title(
        f"NMF Reconstruction ({k} Components)\n"
        f"Error = {error:.2f}"
    )

    fig.canvas.draw_idle()

component_slider.on_changed(update)

plt.show()