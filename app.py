"""
app.py  —  CIFAR-10 Image Classifier  |  Streamlit UI
======================================================
Upload any image → predict with CNN or MobileNetV2 → see Grad-CAM heatmap.
"""

import os, json, io
import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow import keras
from PIL import Image
import cv2
import plotly.graph_objects as go
import plotly.express as px

from gradcam import run_gradcam_pipeline, get_last_conv_layer

# ─── Constants ────────────────────────────────────────────────────────────────
CLASSES = ["✈️ Airplane","🚗 Automobile","🐦 Bird","🐱 Cat","🦌 Deer",
           "🐶 Dog","🐸 Frog","🐴 Horse","🚢 Ship","🚚 Truck"]

CLASSES_PLAIN = ["airplane","automobile","bird","cat","deer",
                 "dog","frog","horse","ship","truck"]

CNN_MODEL_PATH      = "models/cnn_model.keras"
MOBILE_MODEL_PATH   = "models/mobilenet_model.keras"
CNN_METRICS_PATH    = "models/cnn_metrics.json"
MOBILE_METRICS_PATH = "models/mobilenet_metrics.json"
PLOT_DIR            = "plots"

CNN_INPUT_SIZE    = 32
MOBILE_INPUT_SIZE = 96

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CIFAR-10 Image Classifier",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

* { font-family: 'Inter', sans-serif; }

[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0d1117 0%, #161b22 50%, #0d1117 100%);
    min-height: 100vh;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #161b22 0%, #0d1117 100%);
    border-right: 1px solid #30363d;
}
[data-testid="stSidebar"] * { color: #e6edf3 !important; }

h1 { background: linear-gradient(135deg, #58a6ff, #bc8cff, #3fb950);
     -webkit-background-clip: text; -webkit-text-fill-color: transparent;
     font-size: 2.4rem !important; font-weight: 800 !important; }
h2, h3 { color: #e6edf3 !important; }
p, li, span { color: #8b949e; }

.metric-card {
    background: linear-gradient(135deg, #161b22, #21262d);
    border: 1px solid #30363d;
    border-radius: 16px;
    padding: 1.5rem;
    text-align: center;
    transition: transform 0.2s, box-shadow 0.2s;
    margin-bottom: 1rem;
}
.metric-card:hover { transform: translateY(-3px);
    box-shadow: 0 8px 25px rgba(88,166,255,0.15); }
.metric-title { font-size: 0.8rem; font-weight: 600; color: #8b949e;
    text-transform: uppercase; letter-spacing: 1px; margin-bottom: 0.5rem; }
.metric-value { font-size: 2.2rem; font-weight: 800; color: #58a6ff; }
.metric-sub   { font-size: 0.85rem; color: #3fb950; margin-top: 0.25rem; }

.prediction-card {
    background: linear-gradient(135deg, #1a2332, #1f2937);
    border: 2px solid #58a6ff;
    border-radius: 20px;
    padding: 2rem;
    text-align: center;
    box-shadow: 0 0 30px rgba(88,166,255,0.2);
    margin-bottom: 1rem;
}
.pred-label { font-size: 2rem; font-weight: 800; color: #58a6ff; margin: 0.5rem 0; }
.pred-conf  { font-size: 1.1rem; color: #3fb950; font-weight: 600; }

.winner-badge {
    background: linear-gradient(135deg, #3fb950, #2ea043);
    color: white; font-weight: 700; font-size: 0.8rem;
    padding: 0.25rem 0.75rem; border-radius: 20px;
    display: inline-block; margin-bottom: 0.5rem;
}

.stButton>button {
    background: linear-gradient(135deg, #238636, #2ea043) !important;
    color: white !important; font-weight: 700 !important;
    border: none !important; border-radius: 10px !important;
    padding: 0.6rem 2rem !important; font-size: 1rem !important;
    transition: all 0.2s !important; width: 100%;
}
.stButton>button:hover {
    background: linear-gradient(135deg, #2ea043, #3fb950) !important;
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 20px rgba(63,185,80,0.4) !important;
}
.stFileUploader { border: 2px dashed #30363d !important; border-radius: 12px !important; }
.stSelectbox > div { background: #161b22 !important; }

.section-header {
    border-left: 4px solid #58a6ff;
    padding-left: 1rem;
    margin: 1.5rem 0 1rem 0;
    font-size: 1.1rem;
    font-weight: 700;
    color: #e6edf3 !important;
}
.info-box {
    background: #1f2937;
    border: 1px solid #30363d;
    border-radius: 10px;
    padding: 1rem;
    margin: 0.5rem 0;
    font-size: 0.9rem;
    color: #8b949e;
}
</style>
""", unsafe_allow_html=True)

# ─── Model loading ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model_cached(path):
    if not os.path.exists(path):
        return None
    return keras.models.load_model(path)

@st.cache_data(show_spinner=False)
def load_metrics(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)

# ─── Helpers ──────────────────────────────────────────────────────────────────
def preprocess_for_cnn(pil_img):
    img = pil_img.convert("RGB").resize((CNN_INPUT_SIZE, CNN_INPUT_SIZE))
    arr = np.array(img, dtype="float32") / 255.0
    return np.expand_dims(arr, 0)

def preprocess_for_mobilenet(pil_img):
    img = pil_img.convert("RGB").resize((MOBILE_INPUT_SIZE, MOBILE_INPUT_SIZE))
    arr = np.array(img, dtype="float32")
    arr = keras.applications.mobilenet_v2.preprocess_input(arr)
    return np.expand_dims(arr, 0)

def get_original_rgb(pil_img, size):
    return np.array(pil_img.convert("RGB").resize((size, size)), dtype=np.uint8)

def bar_chart(probs, title, color):
    fig = go.Figure(go.Bar(
        x=probs * 100,
        y=CLASSES,
        orientation="h",
        marker=dict(
            color=probs * 100,
            colorscale=[[0,"#21262d"],[0.5, color],[1, color]],
            line=dict(color="#30363d", width=0.5),
        ),
        text=[f"{p*100:.1f}%" for p in probs],
        textposition="outside",
        textfont=dict(color="white", size=11),
    ))
    fig.update_layout(
        title=dict(text=title, font=dict(color="white", size=13)),
        paper_bgcolor="#161b22",
        plot_bgcolor="#161b22",
        height=340,
        margin=dict(l=110, r=80, t=40, b=20),
        xaxis=dict(title="Confidence (%)", color="white",
                   gridcolor="#30363d", range=[0, 115]),
        yaxis=dict(color="white", gridcolor="#30363d"),
        font=dict(color="white"),
    )
    return fig

def training_curve_plotly(history, title, color1, color2, phase_split=None):
    epochs = list(range(1, len(history["accuracy"]) + 1))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=epochs, y=history["accuracy"],
        mode="lines", name="Train", line=dict(color=color1, width=2)))
    fig.add_trace(go.Scatter(x=epochs, y=history["val_accuracy"],
        mode="lines", name="Validation", line=dict(color=color2, width=2, dash="dash")))
    if phase_split:
        fig.add_vline(x=phase_split, line_dash="dot",
                      line_color="#f8d33a", annotation_text="Fine-tune →",
                      annotation_font_color="#f8d33a")
    fig.update_layout(
        title=dict(text=title, font=dict(color="white", size=13)),
        paper_bgcolor="#161b22", plot_bgcolor="#161b22",
        height=280, margin=dict(l=50, r=20, t=45, b=40),
        xaxis=dict(title="Epoch", color="white", gridcolor="#30363d"),
        yaxis=dict(title="Accuracy", color="white", gridcolor="#30363d"),
        legend=dict(font=dict(color="white"), bgcolor="#21262d"),
        font=dict(color="white"),
    )
    return fig

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧠 CIFAR-10 Classifier")
    st.markdown("---")

    st.markdown("### ⚙️ Model Selection")
    model_choice = st.selectbox(
        "Choose model for prediction:",
        ["Custom CNN (from scratch)", "MobileNetV2 (Transfer Learning)", "Both — Compare"],
        index=2,
    )

    st.markdown("### 🎛️ Grad-CAM")
    show_gradcam = st.toggle("Enable Grad-CAM Heatmap", value=True)

    st.markdown("### 📊 Sections")
    show_training = st.toggle("Show Training Curves", value=True)
    show_compare  = st.toggle("Show Model Comparison", value=True)

    st.markdown("---")
    st.markdown("""
    **📦 Dataset:** CIFAR-10  
    **🖼️ Classes:** 10 (60,000 images)  
    **🔵 CNN:** 3 conv blocks, BatchNorm  
    **🟢 Transfer:** MobileNetV2 + fine-tune  
    **🔥 Grad-CAM:** Visual explanations  
    """)

# ─── Header ───────────────────────────────────────────────────────────────────
st.markdown("# 🧠 CIFAR-10 Image Classifier")
st.markdown(
    "<p style='font-size:1.1rem;color:#8b949e;'>CNN from scratch vs Transfer Learning with MobileNetV2 — with Grad-CAM explanations</p>",
    unsafe_allow_html=True,
)

# ─── Load models & metrics ────────────────────────────────────────────────────
cnn_model    = load_model_cached(CNN_MODEL_PATH)
mobile_model = load_model_cached(MOBILE_MODEL_PATH)
cnn_metrics  = load_metrics(CNN_METRICS_PATH)
mobile_metrics = load_metrics(MOBILE_METRICS_PATH)

# ─── Model status & KPI cards ─────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)

cnn_acc_val = cnn_metrics["cnn_test_accuracy"] * 100 if cnn_metrics else None
mob_acc_val = mobile_metrics["mobilenet_test_accuracy"] * 100 if mobile_metrics else None

with c1:
    status = "✅ Loaded" if cnn_model else "⚠️ Not trained"
    val    = f"{cnn_acc_val:.2f}%" if cnn_acc_val else "—"
    st.markdown(f"""<div class="metric-card">
        <div class="metric-title">Custom CNN</div>
        <div class="metric-value">{val}</div>
        <div class="metric-sub">{status}</div>
    </div>""", unsafe_allow_html=True)

with c2:
    status = "✅ Loaded" if mobile_model else "⚠️ Not trained"
    val    = f"{mob_acc_val:.2f}%" if mob_acc_val else "—"
    st.markdown(f"""<div class="metric-card">
        <div class="metric-title">MobileNetV2</div>
        <div class="metric-value" style="color:#3fb950">{val}</div>
        <div class="metric-sub">{status}</div>
    </div>""", unsafe_allow_html=True)

with c3:
    if cnn_acc_val and mob_acc_val:
        delta = mob_acc_val - cnn_acc_val
        st.markdown(f"""<div class="metric-card">
            <div class="metric-title">TL Improvement</div>
            <div class="metric-value" style="color:#f8d33a">+{delta:.2f}%</div>
            <div class="metric-sub">Transfer Learning wins 🏆</div>
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-title">TL Improvement</div>
            <div class="metric-value">—</div>
            <div class="metric-sub">Train models first</div>
        </div>""", unsafe_allow_html=True)

with c4:
    st.markdown(f"""<div class="metric-card">
        <div class="metric-title">Dataset</div>
        <div class="metric-value" style="color:#bc8cff">60K</div>
        <div class="metric-sub">10 classes · CIFAR-10</div>
    </div>""", unsafe_allow_html=True)

st.markdown("---")

# ─── Image Upload & Prediction ────────────────────────────────────────────────
st.markdown('<div class="section-header">🖼️ Upload & Predict</div>', unsafe_allow_html=True)

upload_col, result_col = st.columns([1, 2], gap="large")

with upload_col:
    uploaded = st.file_uploader(
        "Drop an image here (JPG / PNG / WEBP)",
        type=["jpg","jpeg","png","webp","bmp"],
        label_visibility="collapsed",
    )
    if uploaded:
        pil_img = Image.open(uploaded)
        st.image(pil_img, caption="Uploaded Image", use_container_width=True)
        predict_btn = st.button("🚀 Classify Image", use_container_width=True)
    else:
        st.markdown("""<div class="info-box">
            📁 Upload any image of:<br>
            ✈️ Airplane &nbsp; 🚗 Car &nbsp; 🐦 Bird &nbsp; 🐱 Cat &nbsp; 🦌 Deer<br>
            🐶 Dog &nbsp; 🐸 Frog &nbsp; 🐴 Horse &nbsp; 🚢 Ship &nbsp; 🚚 Truck
        </div>""", unsafe_allow_html=True)
        st.info("ℹ️ Upload an image to get started.")
        predict_btn = False

with result_col:
    if uploaded and predict_btn:
        use_cnn    = model_choice in ["Custom CNN (from scratch)", "Both — Compare"]
        use_mobile = model_choice in ["MobileNetV2 (Transfer Learning)", "Both — Compare"]

        # ── CNN prediction ────────────────────────────────────────────────────
        if use_cnn:
            if cnn_model is None:
                st.error("❌ CNN model not found. Run `train_cnn.py` first.")
            else:
                with st.spinner("🔵 CNN predicting …"):
                    inp   = preprocess_for_cnn(pil_img)
                    probs = cnn_model.predict(inp, verbose=0)[0]
                    top_i = int(np.argmax(probs))

                st.markdown(f"""<div class="prediction-card">
                    <div style="color:#8b949e;font-size:0.85rem;font-weight:600;text-transform:uppercase;">Custom CNN</div>
                    <div class="pred-label">{CLASSES[top_i]}</div>
                    <div class="pred-conf">Confidence: {probs[top_i]*100:.1f}%</div>
                </div>""", unsafe_allow_html=True)

                st.plotly_chart(
                    bar_chart(probs, "CNN — Class Probabilities", "#58a6ff"),
                    use_container_width=True,
                )

                if show_gradcam:
                    with st.spinner("🔥 Generating Grad-CAM …"):
                        orig = get_original_rgb(pil_img, CNN_INPUT_SIZE)
                        try:
                            _, overlay = run_gradcam_pipeline(
                                cnn_model, inp, orig, pred_index=top_i)
                            overlay_pil = Image.fromarray(overlay).resize(
                                (300, 300), Image.NEAREST)
                            st.markdown("**🔥 Grad-CAM — CNN**")
                            st.image(overlay_pil, caption="Where the CNN focuses",
                                     use_container_width=True)
                        except Exception as e:
                            st.warning(f"Grad-CAM unavailable for CNN: {e}")

        # ── MobileNetV2 prediction ────────────────────────────────────────────
        if use_mobile:
            if mobile_model is None:
                st.error("❌ MobileNetV2 model not found. Run `train_mobilenet.py` first.")
            else:
                with st.spinner("🟢 MobileNetV2 predicting …"):
                    inp_m  = preprocess_for_mobilenet(pil_img)
                    probs_m = mobile_model.predict(inp_m, verbose=0)[0]
                    top_m   = int(np.argmax(probs_m))

                badge = '<span class="winner-badge">🏆 Higher Accuracy</span>' if mob_acc_val and cnn_acc_val and mob_acc_val > cnn_acc_val else ""
                st.markdown(f"""<div class="prediction-card" style="border-color:#3fb950;box-shadow:0 0 30px rgba(63,185,80,0.2);">
                    <div>{badge}</div>
                    <div style="color:#8b949e;font-size:0.85rem;font-weight:600;text-transform:uppercase;">MobileNetV2</div>
                    <div class="pred-label" style="color:#3fb950">{CLASSES[top_m]}</div>
                    <div class="pred-conf">Confidence: {probs_m[top_m]*100:.1f}%</div>
                </div>""", unsafe_allow_html=True)

                st.plotly_chart(
                    bar_chart(probs_m, "MobileNetV2 — Class Probabilities", "#3fb950"),
                    use_container_width=True,
                )

                if show_gradcam:
                    with st.spinner("🔥 Generating Grad-CAM (MobileNetV2) …"):
                        orig_m = get_original_rgb(pil_img, MOBILE_INPUT_SIZE)
                        try:
                            # MobileNetV2 last conv layer
                            last_conv = "Conv_1"
                            # find it inside sub-model
                            for layer in mobile_model.layers:
                                if hasattr(layer, "layers"):  # it's a sub-model
                                    for sl in reversed(layer.layers):
                                        if isinstance(sl, keras.layers.Conv2D):
                                            last_conv = sl.name
                                            break
                                    break
                            _, overlay_m = run_gradcam_pipeline(
                                mobile_model, inp_m, orig_m,
                                pred_index=top_m,
                                last_conv_layer_name=last_conv)
                            overlay_pil_m = Image.fromarray(overlay_m).resize(
                                (300, 300), Image.LANCZOS)
                            st.markdown("**🔥 Grad-CAM — MobileNetV2**")
                            st.image(overlay_pil_m,
                                     caption="Where MobileNetV2 focuses",
                                     use_container_width=True)
                        except Exception as e:
                            st.warning(f"Grad-CAM unavailable for MobileNetV2: {e}")

    elif not uploaded:
        st.markdown("""<div class="info-box" style="padding:3rem;text-align:center;">
            <div style="font-size:3rem;">🎯</div>
            <div style="color:#e6edf3;font-weight:700;font-size:1.1rem;margin-top:0.5rem;">
                Predictions appear here
            </div>
            <div style="margin-top:0.5rem;">Upload an image and click Classify</div>
        </div>""", unsafe_allow_html=True)

# ─── Training Curves ──────────────────────────────────────────────────────────
if show_training and (cnn_metrics or mobile_metrics):
    st.markdown("---")
    st.markdown('<div class="section-header">📈 Training Curves</div>', unsafe_allow_html=True)

    t1, t2 = st.columns(2)
    with t1:
        if cnn_metrics:
            st.plotly_chart(
                training_curve_plotly(cnn_metrics["history"],
                                      "Custom CNN — Validation Accuracy",
                                      "#58a6ff", "#3d6fff"),
                use_container_width=True,
            )
    with t2:
        if mobile_metrics:
            n_head = 10
            st.plotly_chart(
                training_curve_plotly(mobile_metrics["history"],
                                      "MobileNetV2 — Validation Accuracy",
                                      "#3fb950", "#2ea043",
                                      phase_split=n_head + 0.5),
                use_container_width=True,
            )

# ─── Model Comparison ─────────────────────────────────────────────────────────
if show_compare and cnn_metrics and mobile_metrics:
    st.markdown("---")
    st.markdown('<div class="section-header">⚡ Model Comparison</div>', unsafe_allow_html=True)

    mc1, mc2, mc3 = st.columns(3)

    cnn_a  = cnn_metrics["cnn_test_accuracy"] * 100
    mob_a  = mobile_metrics["mobilenet_test_accuracy"] * 100
    cnn_l  = cnn_metrics["cnn_test_loss"]
    mob_l  = mobile_metrics["mobilenet_test_loss"]

    with mc1:
        fig = go.Figure(go.Bar(
            x=["Custom CNN", "MobileNetV2"],
            y=[cnn_a, mob_a],
            marker_color=["#58a6ff", "#3fb950"],
            text=[f"{cnn_a:.2f}%", f"{mob_a:.2f}%"],
            textposition="outside",
            textfont=dict(color="white", size=13, family="Inter"),
        ))
        fig.update_layout(
            title=dict(text="Test Accuracy", font=dict(color="white")),
            paper_bgcolor="#161b22", plot_bgcolor="#161b22",
            yaxis=dict(range=[0, 105], color="white", gridcolor="#30363d"),
            xaxis=dict(color="white"),
            height=300, margin=dict(t=40, b=20, l=40, r=20),
            font=dict(color="white"),
        )
        st.plotly_chart(fig, use_container_width=True)

    with mc2:
        fig2 = go.Figure(go.Bar(
            x=["Custom CNN", "MobileNetV2"],
            y=[cnn_l, mob_l],
            marker_color=["#f85149", "#d29922"],
            text=[f"{cnn_l:.4f}", f"{mob_l:.4f}"],
            textposition="outside",
            textfont=dict(color="white", size=13),
        ))
        fig2.update_layout(
            title=dict(text="Test Loss (lower=better)", font=dict(color="white")),
            paper_bgcolor="#161b22", plot_bgcolor="#161b22",
            yaxis=dict(color="white", gridcolor="#30363d"),
            xaxis=dict(color="white"),
            height=300, margin=dict(t=40, b=20, l=40, r=20),
            font=dict(color="white"),
        )
        st.plotly_chart(fig2, use_container_width=True)

    with mc3:
        # Gauge for MobileNetV2 accuracy
        fig3 = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=mob_a,
            delta=dict(reference=cnn_a, valueformat=".2f",
                       increasing=dict(color="#3fb950")),
            number=dict(suffix="%", font=dict(color="white", size=28)),
            gauge=dict(
                axis=dict(range=[0, 100], tickcolor="white",
                           tickfont=dict(color="white")),
                bar=dict(color="#3fb950"),
                bgcolor="#21262d",
                bordercolor="#30363d",
                steps=[
                    dict(range=[0, cnn_a], color="#58a6ff"),
                    dict(range=[cnn_a, 100], color="#21262d"),
                ],
                threshold=dict(line=dict(color="#f8d33a", width=3),
                               thickness=0.75, value=cnn_a),
            ),
            title=dict(text="MobileNetV2 Accuracy<br><span style='font-size:0.8em;color:#8b949e'>vs CNN baseline</span>",
                       font=dict(color="white")),
        ))
        fig3.update_layout(
            paper_bgcolor="#161b22",
            height=300, margin=dict(t=40, b=20, l=20, r=20),
            font=dict(color="white"),
        )
        st.plotly_chart(fig3, use_container_width=True)

    # Summary table
    st.markdown("#### 📋 Detailed Comparison")
    col_h1, col_h2 = st.columns([1, 3])
    with col_h2:
        import pandas as pd
        df = pd.DataFrame({
            "Metric":         ["Test Accuracy", "Test Loss", "Input Size",
                               "Base Weights", "Training Strategy", "Epochs"],
            "Custom CNN":     [f"{cnn_a:.2f}%", f"{cnn_l:.4f}", "32×32",
                               "Random Init", "End-to-end",
                               str(len(cnn_metrics["history"]["accuracy"]))],
            "MobileNetV2":    [f"{mob_a:.2f}%", f"{mob_l:.4f}", "96×96",
                               "ImageNet", "Freeze → Fine-tune",
                               str(len(mobile_metrics["history"]["accuracy"]))],
        })
        st.dataframe(df, use_container_width=True, hide_index=True)

# ─── Footer ───────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center;color:#484f58;font-size:0.85rem;padding:1rem 0;">
    🧠 CIFAR-10 Image Classifier &nbsp;|&nbsp; CNN from Scratch + MobileNetV2 Transfer Learning + Grad-CAM<br>
    Built with TensorFlow · Keras · Streamlit · Plotly
</div>
""", unsafe_allow_html=True)
