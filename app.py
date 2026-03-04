import gdown
from pathlib import Path

# ── Auto-download models from Google Drive if not present
MODEL_DIR = Path("models_saved")
MODEL_DIR.mkdir(exist_ok=True)

eff_path = MODEL_DIR / "efficientnet_best.pt"
cnn_path = MODEL_DIR / "cnn_best.pt"

if not eff_path.exists():
    gdown.download(
        "https://drive.google.com/uc?id=1BBLdSeg35Y2REGsyOgzyWcLMyvfXXnnX",
        str(eff_path), quiet=False
    )

if not cnn_path.exists():
    gdown.download(
        "https://drive.google.com/uc?id=1nFkK3Tlh-l-jkLpAp87vO4v9aCwqVCKB",
        str(cnn_path), quiet=False
    )

import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import cv2
from PIL import Image
from torchvision import transforms
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

# ── Config
CLASSES     = ["glioma", "meningioma", "notumor", "pituitary"]
NUM_CLASSES = 4
IMG_SIZE    = 224
MEAN        = [0.485, 0.456, 0.406]
STD         = [0.229, 0.224, 0.225]
device      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_INFO = {
    "glioma":     ("Glioma Tumor",       "#E74C3C", "🔴"),
    "meningioma": ("Meningioma Tumor",   "#F39C12", "🟠"),
    "notumor":    ("No Tumor Detected",  "#2ECC71", "🟢"),
    "pituitary":  ("Pituitary Tumor",    "#3498DB", "🔵"),
}

# ── Page Setup
st.set_page_config(page_title="Brain Tumor Classifier", page_icon="🧠", layout="wide")

st.markdown("""
<style>
.stApp { background: #0d1117; color: #e6edf3; }
[data-testid="stSidebar"] { background: #161b22; }
.pred-box {
    background: #161b22;
    border-left: 5px solid #58a6ff;
    border-radius: 8px;
    padding: 16px 20px;
    margin: 12px 0;
}
.pred-class { font-size: 24px; font-weight: 700; color: #58a6ff; }
.pred-conf  { font-size: 15px; color: #8b949e; margin-top: 4px; }
.cls-card {
    background: #161b22;
    border-radius: 8px;
    padding: 14px;
    text-align: center;
    border-top: 3px solid;
    margin: 4px;
}
</style>
""", unsafe_allow_html=True)

# ── Model Definitions
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, pool=True):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=False),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=False),
        ]
        if pool: layers.append(nn.MaxPool2d(2, 2))
        self.block = nn.Sequential(*layers)
    def forward(self, x): return self.block(x)

class CustomCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.model_name = "CustomCNN"
        self.features = nn.Sequential(
            ConvBlock(3, 32), ConvBlock(32, 64), ConvBlock(64, 128),
            ConvBlock(128, 256), ConvBlock(256, 512), ConvBlock(512, 512, pool=False),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 512), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.25),
            nn.Linear(256, NUM_CLASSES),
        )
    def forward(self, x): return self.classifier(self.pool(self.features(x)))
    def get_gradcam_layer(self): return self.features[-1].block[-2]

class EfficientNetTL(nn.Module):
    def __init__(self):
        super().__init__()
        self.model_name = "EfficientNet-B0"
        base = efficientnet_b0(weights=None)
        self.features   = base.features
        self.avgpool    = base.avgpool
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(1280, 512), nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(512, NUM_CLASSES),
        )
    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)
    def get_gradcam_layer(self): return self.features[-1]

# ── Load Model (cached)
@st.cache_resource
def load_model(choice):
    if choice == "EfficientNet-B0":
        model = EfficientNetTL()
        path  = MODEL_DIR / "efficientnet_best.pt"
    else:
        model = CustomCNN()
        path  = MODEL_DIR / "cnn_best.pt"

    if path.exists():
        ckpt = torch.load(path, map_location="cpu")
        model.load_state_dict(ckpt["state_dict"])
        val_acc = ckpt.get("val_acc", 0)
    else:
        val_acc = 0.0
        st.warning(f"No checkpoint found at {path}")

    model.eval()
    return model, val_acc

# ── Transforms
val_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
raw_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
])

# ── GradCAM
class GradCAM:
    def __init__(self, model):
        self.model       = model
        self.activations = None
        self.gradients   = None
        self._hooks      = []
        layer = model.get_gradcam_layer()
        self._hooks.append(layer.register_forward_hook(
            lambda m, i, o: setattr(self, 'activations', o.detach())))
        self._hooks.append(layer.register_full_backward_hook(
            lambda m, gi, go: setattr(self, 'gradients', go[0].detach())))

    @torch.enable_grad()
    def generate(self, img):
        self.model.zero_grad()
        logits = self.model(img)
        pred   = logits.argmax(1).item()
        conf   = torch.softmax(logits, 1)[0, pred].item()
        logits[0, pred].backward()
        weights = self.gradients[0].mean(dim=(1, 2))
        cam     = (weights[:, None, None] * self.activations[0]).sum(0)
        cam     = F.relu(cam).cpu().numpy()
        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        return cv2.resize(cam, (IMG_SIZE, IMG_SIZE)), pred, conf

    def overlay(self, raw_tensor, heatmap, alpha=0.4):
        img     = (raw_tensor.squeeze(0).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        colored = cv2.applyColorMap((heatmap * 255).astype(np.uint8), cv2.COLORMAP_JET)
        colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
        return cv2.addWeighted(img, 1 - alpha, colored, alpha, 0)

    def remove_hooks(self):
        for h in self._hooks: h.remove()

# ── Sidebar
with st.sidebar:
    st.markdown("## 🧠 Brain Tumor Classifier")
    st.markdown("---")
    model_choice = st.selectbox("Select Model", ["EfficientNet-B0", "Custom CNN"])
    model, val_acc = load_model(model_choice)
    st.markdown(f"""
    **Model:** {model_choice}
    **Val Accuracy:** {val_acc*100:.2f}%
    **Device:** {str(device).upper()}
    """)
    st.markdown("---")
    st.warning("⚠️ For educational purposes only. Not for clinical use.")

# ── Main
st.markdown("## 🧠 Brain Tumor MRI Classification")
st.markdown("Upload a brain MRI scan to classify it and see where the model looks (Grad-CAM).")
st.markdown("---")

uploaded = st.file_uploader("Upload MRI Image (JPG / PNG)", type=["jpg","jpeg","png"])

if uploaded:
    pil_img = Image.open(uploaded).convert("RGB")

    img_norm = val_tf(pil_img).unsqueeze(0)
    img_raw  = raw_tf(pil_img).unsqueeze(0)

    # Inference
    with torch.no_grad():
        probs = torch.softmax(model(img_norm), dim=1)[0].numpy()
    pred      = int(np.argmax(probs))
    pred_key  = CLASSES[pred]
    pred_name, pred_color, pred_icon = CLASS_INFO[pred_key]
    confidence = probs[pred] * 100

    # GradCAM
    cam = GradCAM(model)
    heatmap, _, _ = cam.generate(img_norm)
    overlay_img   = cam.overlay(img_raw, heatmap)
    cam.remove_hooks()

    # Prediction banner
    st.markdown(f"""
    <div class="pred-box">
        <div class="pred-class">{pred_icon} {pred_name}</div>
        <div class="pred-conf">Confidence: <strong style="color:{pred_color}">{confidence:.1f}%</strong>
        &nbsp;|&nbsp; Model: {model_choice}</div>
    </div>
    """, unsafe_allow_html=True)

    # Images row
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("#### Original MRI")
        st.image(pil_img, use_container_width=True)
    with c2:
        st.markdown("#### Grad-CAM Heatmap")
        fig, ax = plt.subplots(facecolor="#0d1117")
        ax.imshow(heatmap, cmap="jet"); ax.axis("off")
        st.pyplot(fig); plt.close()
    with c3:
        st.markdown("#### Overlay")
        st.image(overlay_img, use_container_width=True)

    st.markdown("---")

    # Probability bars
    st.markdown("#### Confidence per Class")
    fig2, ax2 = plt.subplots(figsize=(8, 3), facecolor="#161b22")
    ax2.set_facecolor("#161b22")
    colors = [CLASS_INFO[c][1] for c in CLASSES]
    bars   = ax2.barh([CLASS_INFO[c][0] for c in CLASSES],
                       probs * 100, color=colors, height=0.5)
    for bar, p in zip(bars, probs):
        ax2.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
                 f"{p*100:.1f}%", va="center", color="white", fontweight="bold")
    ax2.set_xlim(0, 115); ax2.set_xlabel("Confidence (%)", color="white")
    ax2.tick_params(colors="white"); ax2.spines[:].set_color("#30363d")
    ax2.grid(axis="x", color="#30363d", linestyle="--", alpha=0.4)
    st.pyplot(fig2); plt.close()

    # Per-class cards
    st.markdown("---")
    cols = st.columns(4)
    for i, (cls_key, (cls_name, cls_color, icon)) in enumerate(CLASS_INFO.items()):
        j = CLASSES.index(cls_key)
        with cols[i]:
            st.markdown(f"""
            <div class="cls-card" style="border-color:{cls_color}">
                <div style="font-size:20px">{icon}</div>
                <div style="color:#8b949e;font-size:12px">{cls_name}</div>
                <div style="font-size:22px;font-weight:700;color:{cls_color}">{probs[j]*100:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)
else:
    st.info("👆 Upload an MRI image to get started")
    st.markdown("""
    | Class | Description |
    |-------|-------------|
    | 🔴 Glioma | Most common malignant brain tumor |
    | 🟠 Meningioma | Usually benign, arises from meninges |
    | 🟢 No Tumor | Healthy brain MRI |
    | 🔵 Pituitary | Tumor in pituitary gland |
    """)
