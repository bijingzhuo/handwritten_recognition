import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import models, datasets, transforms

import streamlit as st
from PIL import Image

from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# canvas (optional)
try:
    from streamlit_drawable_canvas import st_canvas
    HAS_CANVAS = True
except ImportError:
    HAS_CANVAS = False

# project path
BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from models.cnn import SimpleCNN
from utils.preprocess import preprocess_cv_image
from utils.datasets import preprocess_numpy_to_tensor
from utils.traditional import hog_from_numpy
from joblib import load


# ---------------- Utility functions ----------------

def pil_to_cv2_bgr(img_pil: Image.Image) -> np.ndarray:
    img_rgb = np.array(img_pil.convert("RGB"))
    img_bgr = img_rgb[:, :, ::-1]
    return img_bgr


def preprocess_for_resnet_from_processed28(img28: np.ndarray, device: torch.device):
    tensor = torch.from_numpy(img28).unsqueeze(0).unsqueeze(0)
    tensor = tensor.to(device=device, dtype=torch.float32)

    tensor = F.interpolate(
        tensor, size=(224, 224), mode="bilinear", align_corners=False
    )
    tensor = tensor.expand(-1, 3, -1, -1)

    tensor = (tensor - 0.5) / 0.5
    return tensor


def topk_from_probs(probs: np.ndarray, k: int = 3):
    k = min(k, probs.shape[0])
    idx = np.argsort(probs)[-k:][::-1]
    return idx, probs[idx]


# ---------------- Model loading (cached) ----------------

@st.cache_resource
def load_cnn_model(device: torch.device):
    model_path = BASE_DIR / "models" / "cnn_best.pth"
    model = SimpleCNN(num_classes=10)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


@st.cache_resource
def load_resnet_model(device: torch.device):
    model_path = BASE_DIR / "models" / "resnet18_mnist.pth"
    model = models.resnet18(weights=None)
    in_features = model.fc.in_features
    model.fc = torch.nn.Linear(in_features, 10)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


@st.cache_resource
def load_traditional_model():
    model_path = BASE_DIR / "models" / "traditional_hog_svm.joblib"
    clf = load(model_path)
    return clf


# ---------------- Single image prediction ----------------

def predict_cnn(processed28: np.ndarray, device: torch.device):
    model = load_cnn_model(device)
    tensor = preprocess_numpy_to_tensor(processed28, device=device)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    return int(np.argmax(probs)), probs


def predict_resnet(processed28: np.ndarray, device: torch.device):
    model = load_resnet_model(device)
    tensor = preprocess_for_resnet_from_processed28(processed28, device)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    return int(np.argmax(probs)), probs


def predict_traditional(processed28: np.ndarray):
    clf = load_traditional_model()
    feat = hog_from_numpy(processed28).reshape(1, -1)
    pred = clf.predict(feat)[0]
    return int(pred)


# ---------------- Real-time model evaluation ----------------

@st.cache_data(show_spinner=True)
def evaluate_cnn(test_samples: int, device_str: str):
    device = torch.device(device_str)
    data_root = BASE_DIR / "data"

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    full_test = datasets.MNIST(root=data_root, train=False, download=True, transform=transform)

    ds = Subset(full_test, range(min(test_samples, len(full_test))))
    loader = DataLoader(ds, batch_size=128, shuffle=False, num_workers=0)

    model = load_cnn_model(device)
    preds, labels = [], []

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            _, p = logits.max(1)
            preds.append(p.cpu().numpy())
            labels.append(y.cpu().numpy())

    y_pred = np.concatenate(preds)
    y_true = np.concatenate(labels)
    return accuracy_score(y_true, y_pred), confusion_matrix(y_true, y_pred)


@st.cache_data(show_spinner=True)
def evaluate_traditional(test_samples: int):
    data_root = BASE_DIR / "data"
    transform = transforms.ToTensor()
    full_test = datasets.MNIST(root=data_root, train=False, download=True, transform=transform)

    ds = Subset(full_test, range(min(test_samples, len(full_test))))
    clf = load_traditional_model()

    feats, labels = [], []
    for img, y in ds:
        feat = hog_from_numpy(img.squeeze(0).numpy())
        feats.append(feat)
        labels.append(y)

    X = np.stack(feats)
    y_true = np.array(labels)
    y_pred = clf.predict(X)
    return accuracy_score(y_true, y_pred), confusion_matrix(y_true, y_pred)


@st.cache_data(show_spinner=True)
def evaluate_resnet(test_samples: int, device_str: str):
    device = torch.device(device_str)
    data_root = BASE_DIR / "data"

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x.expand(3, -1, -1)),
        transforms.Normalize([0.5] * 3, [0.5] * 3),
    ])

    full_test = datasets.MNIST(root=data_root, train=False, download=True, transform=transform)

    ds = Subset(full_test, range(min(test_samples, len(full_test))))
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)

    model = load_resnet_model(device)
    preds, labels = [], []

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            _, p = logits.max(1)
            preds.append(p.cpu().numpy())
            labels.append(y.cpu().numpy())

    y_pred = np.concatenate(preds)
    y_true = np.concatenate(labels)
    return accuracy_score(y_true, y_pred), confusion_matrix(y_true, y_pred)


def plot_cm(cm: np.ndarray, title: str):
    fig, ax = plt.subplots(figsize=(4, 4))
    disp = ConfusionMatrixDisplay(cm, display_labels=list(range(10)))
    disp.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
    plt.title(title)
    plt.tight_layout()
    return fig


# ---------------- Streamlit UI ----------------

def main():
    st.set_page_config(page_title="Handwritten Digit Recognition", layout="wide")

    st.title("Handwritten Digit Recognition Demo")
    st.write(
        "This interface demonstrates three models:\n"
        "- HOG + SVM\n"
        "- SimpleCNN\n"
        "- ResNet18\n"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_str = str(device)
    st.sidebar.write(f"**Device:** {device}")

    # ------------- Model selection -------------
    st.sidebar.subheader("Model selection")
    model_name = st.sidebar.selectbox("Choose model", ["SimpleCNN", "ResNet18", "HOG + SVM"])
    show_probs = st.sidebar.checkbox("Show probability bar chart (CNN / ResNet)", True)

    st.sidebar.subheader("Evaluation settings (real-time)")
    cnn_n = st.sidebar.slider("CNN test samples", 1000, 10000, 2000, 1000)
    trad_n = st.sidebar.slider("HOG+SVM test samples", 1000, 5000, 2000, 1000)
    resnet_n = st.sidebar.slider("ResNet test samples", 500, 2000, 1000, 500)

    # ------------- Input area -------------
    col1, col2 = st.columns(2)

    original_pil = None

    with col1:
        st.subheader("1. Input image")

        mode = st.radio("Input type", ["Upload image"] + (["Draw digit (canvas)"] if HAS_CANVAS else []))

        if mode == "Upload image":
            f = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])
            if f:
                original_pil = Image.open(f)
                st.image(original_pil, caption="Original image", use_column_width=True)

        elif mode == "Draw digit (canvas)":
            canvas = st_canvas(
                fill_color="rgba(0, 0, 0, 1)",
                stroke_width=10,
                stroke_color="#FFFFFF",
                background_color="#000000",
                height=280,
                width=280,
                drawing_mode="freedraw",
                key="canvas",
            )
            if canvas.image_data is not None:
                img = Image.fromarray(canvas.image_data.astype(np.uint8)).convert("RGB")
                original_pil = img
                st.image(img, caption="Canvas image", use_column_width=True)

    processed28 = None

    with col2:
        st.subheader("2. Preprocessed 28×28 image")
        if original_pil is None:
            st.info("Upload or draw an image.")
        else:
            img_bgr = pil_to_cv2_bgr(original_pil)
            processed28 = preprocess_cv_image(img_bgr, (28, 28), invert=True)
            st.image(processed28, width=200, caption="Processed image")

            st.subheader("3. Prediction")

            if st.button("Predict"):
                if model_name == "SimpleCNN":
                    pred, probs = predict_cnn(processed28, device)
                    st.success(f"SimpleCNN Prediction: {pred}")
                    top_idx, top_probs = topk_from_probs(probs)
                    st.table({"Class": top_idx, "Prob": top_probs})
                    if show_probs:
                        st.bar_chart(probs)

                elif model_name == "ResNet18":
                    pred, probs = predict_resnet(processed28, device)
                    st.success(f"ResNet18 Prediction: {pred}")
                    top_idx, top_probs = topk_from_probs(probs)
                    st.table({"Class": top_idx, "Prob": top_probs})
                    if show_probs:
                        st.bar_chart(probs)

                else:
                    pred = predict_traditional(processed28)
                    st.success(f"HOG + SVM Prediction: {pred}")
                    st.info("No probability output for SVM.")

    st.markdown("---")
    st.header("Model comparison (same input)")

    if original_pil:
        if st.button("Compare all models"):
            img_bgr = pil_to_cv2_bgr(original_pil)
            processed28 = preprocess_cv_image(img_bgr, (28, 28), invert=True)

            p1, _ = predict_cnn(processed28, device)
            p2, _ = predict_resnet(processed28, device)
            p3 = predict_traditional(processed28)

            st.table({
                "Model": ["SimpleCNN", "ResNet18", "HOG+SVM"],
                "Prediction": [p1, p2, p3]
            })
    else:
        st.info("Upload or draw an image to compare models.")

    st.markdown("---")
    st.header("Real-time MNIST evaluation")

    if st.button("Run Evaluation"):
        with st.spinner("Evaluating models..."):
            acc_cnn, cm_cnn = evaluate_cnn(cnn_n, device_str)
            acc_trad, cm_trad = evaluate_traditional(trad_n)
            acc_resnet, cm_resnet = evaluate_resnet(resnet_n, device_str)

        st.subheader("Summary")
        st.table({
            "Model": ["SimpleCNN", "HOG+SVM", "ResNet18"],
            "Samples": [cnn_n, trad_n, resnet_n],
            "Accuracy": [acc_cnn, acc_trad, acc_resnet],
        })

        c1, c2, c3 = st.columns(3)
        with c1:
            st.pyplot(plot_cm(cm_cnn, "CNN"))
        with c2:
            st.pyplot(plot_cm(cm_trad, "HOG + SVM"))
        with c3:
            st.pyplot(plot_cm(cm_resnet, "ResNet18"))


if __name__ == "__main__":
    main()
