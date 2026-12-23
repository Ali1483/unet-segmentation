import glob, json, os
import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras import layers, Model

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = json.load(open(f"{HERE}/config.json"))
SIZE = (CFG["size"], CFG["size"])

def conv_block(x, filters):
    for _ in range(2):
        x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    return x

def build_unet():
    inputs = x = layers.Input((*SIZE, 3))
    skips = []
    for filters in (32, 64, 128, 256):
        x = conv_block(x, filters)
        skips.append((filters, x))
        x = layers.MaxPooling2D(2)(x)
    x = conv_block(x, 512)
    for filters, skip in reversed(skips):
        x = layers.Conv2DTranspose(filters, 2, strides=2, padding="same")(x)
        x = conv_block(layers.Concatenate()([x, skip]), filters)
    return Model(inputs, layers.Conv2D(1, 1, activation="sigmoid")(x))

@st.cache_resource
def load_model(key):
    model = build_unet()
    with np.load(f"{HERE}/{key}.npz") as f:
        model.set_weights([f[f"arr_{i}"].astype(np.float32) for i in range(len(f.files))])
    return model

st.set_page_config(page_title="U-Net Segmentation", layout="wide")
st.title("U-Net Binary Segmentation")

TASKS = {"Pedestrians (Penn-Fudan)": "pedestrian",
         f"Liver ultrasound (target: {CFG['liver_target']})": "liver"}
key = TASKS[st.sidebar.radio("Dataset", list(TASKS))]
threshold = st.sidebar.slider("Threshold", 0.05, 0.95, CFG["threshold"], 0.05)
scores = CFG["scores"][key]
st.sidebar.markdown(f"**Test set average**  \nDice {scores['dice']:.3f}  \nIoU {scores['iou']:.3f}")
if key == "liver":
    st.warning("Educational demo, not for medical use.")

samples = {os.path.basename(m).replace("_mask.png", ""): m
           for m in sorted(glob.glob(f"{HERE}/samples/{key}/*_mask.png"))}
UPLOAD = "Upload my own image"
choice = st.selectbox("Sample test image", [*samples, UPLOAD], key=f"sample_{key}")
truth = None
if choice == UPLOAD:
    left, right = st.columns(2)
    file = left.file_uploader("Image", ["png", "jpg", "jpeg"], key=f"image_{key}")
    truth_file = right.file_uploader("Ground-truth mask (optional)", ["png"], key=f"mask_{key}")
    if file is None:
        st.info("Upload an image to see the prediction.")
        st.stop()
    image = Image.open(file).convert("RGB")
    if truth_file:   # any non-zero pixel counts as foreground
        truth = np.array(Image.open(truth_file))
        truth = (truth.max(-1) if truth.ndim == 3 else truth) > 0
else:
    image = Image.open(samples[choice].replace("_mask.png", ".png")).convert("RGB")
    truth = np.array(Image.open(samples[choice])) > 0

x = np.asarray(image.resize(SIZE, Image.BILINEAR), np.float32)[None] / 255.0
prob = load_model(key).predict(x, verbose=0)[0, ..., 0]
small = prob >= threshold
to_full = lambda a, mode: np.asarray(Image.fromarray(a).resize(image.size, mode))
mask = to_full(small.astype(np.uint8) * 255, Image.NEAREST)
overlay = np.array(image, np.float32)
overlay[mask > 0] = 0.55 * overlay[mask > 0] + 0.45 * np.array([255, 40, 40])

panels = [("Original image", image)]
if truth is not None:
    panels.append(("Ground truth", truth.astype(np.uint8) * 255))
panels += [("U-Net prediction", mask), ("Overlay", overlay.astype(np.uint8)),
           ("Probability map", to_full((prob * 255).astype(np.uint8), Image.BILINEAR))]
for column, (title, picture) in zip(st.columns(len(panels)), panels):
    column.image(picture, caption=title)

cols = st.columns(3)
cols[0].metric("Foreground area", f"{small.mean():.1%}")
if truth is not None:
    t = np.asarray(Image.fromarray(truth.astype(np.uint8)).resize(SIZE, Image.NEAREST)) > 0
    inter, eps = (t & small).sum(), 1e-7
    cols[1].metric("Dice", f"{(2 * inter + eps) / (t.sum() + small.sum() + eps):.3f}")
    cols[2].metric("IoU", f"{(inter + eps) / ((t | small).sum() + eps):.3f}")
