from pathlib import Path
import json
import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import pydicom
from PIL import Image, ImageDraw
from torchvision import transforms

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model" / "ct_model.pth"
ANNOTATIONS_PATH = ROOT / "dataset" / "tampered_annotations.json"
DATA_RESULTS_DIR = Path(r"C:\Users\thasl\Downloads\DEEPFAKE\data\Results")

st.set_page_config(
    page_title="CT Insight",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ---------------- DESIGN SYSTEM ----------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
:root {
    --bg: #091522; --surface: #102235; --surface2: #142B40;
    --border: #263E52; --teal: #45D4C5; --white: #F1F6FA; --muted: #9BB0C1;
}
.stApp {
    background: radial-gradient(ellipse at 80% 0%, #102C40 0%, transparent 45%), var(--bg);
    color: var(--white); font-family: 'DM Sans', sans-serif;
}
header, footer, #MainMenu {visibility:hidden;}
.block-container {max-width: 1350px; padding: 1.5rem 2.5rem 3rem;}
h1,h2,h3,h4 {font-family: 'Manrope', sans-serif !important; color: var(--white) !important; letter-spacing: -0.6px;}
p, label, .stMarkdown {font-family: 'DM Sans', sans-serif;}
section[data-testid="stFileUploader"] {
    background: #12283B; border: 1px dashed #438A91; border-radius: 15px; padding: 12px;
}
section[data-testid="stFileUploader"]:hover {border-color: var(--teal); background: #173348;}
section[data-testid="stFileUploader"] * {color: #DCE9F1 !important;}
section[data-testid="stFileUploader"] button {
    background: #1B4054 !important; border: 1px solid #3D6679 !important;
    color: white !important; border-radius: 8px !important;
}
.stButton > button {
    width: 100%; min-height: 49px; border-radius: 10px;
    background: linear-gradient(100deg,#16A89D,#31C6B4) !important;
    color: #061A23 !important; font-weight: 700 !important; font-size: 15px !important;
    border: none !important; box-shadow: 0 5px 18px #16A89D25; transition: 0.2s ease;
}
.stButton > button:hover {background: #58E0D0 !important; transform: translateY(-1px);}
.stButton > button:disabled {background: #294252 !important; color: #8196A6 !important; box-shadow: none;}
[data-testid="stAlert"] {background: #142B40; border: 1px solid #29485C; border-radius: 11px; color: #DCE9F1;}
[data-testid="stImage"] img {border-radius: 12px;}
[data-testid="stMetric"] {background: #142B40; border: 1px solid var(--border); border-radius: 12px; padding: 16px;}
[data-testid="stMetricLabel"] {color: var(--muted) !important;}
[data-testid="stMetricValue"] {color: var(--white) !important;}
[data-testid="stProgressBar"] > div > div {background: var(--teal);}
hr {border-color: #263B4D;}
div[data-testid="stVerticalBlockBorderWrapper"] {background: #102235; border: 1px solid #263E52; border-radius: 15px;}
.small-label {color: #51D5C8; font-size: 11px; font-weight: 700; letter-spacing: 1.7px;}
.muted {color: #9BB0C1; font-size: 14px;}
.topbar {display:flex; align-items:center; justify-content:space-between; padding: 12px 0 22px; border-bottom: 1px solid #263B4C; margin-bottom: 32px;}
.brand {font-family: 'Manrope',sans-serif; font-size: 19px; font-weight: 800; letter-spacing: 1px; color: #F1F6FA;}
.brand span {color:#45D4C5;}
.hero {padding: 8px 0 28px;}
.hero h1 {font-size: clamp(30px,4vw,43px); line-height: 1.15; margin: 12px 0;}
.panel-title {font-family: 'Manrope',sans-serif; font-weight: 700; font-size: 19px; color: #F1F6FA;}
.result-card {padding: 23px; border-radius: 14px; margin: 10px 0;}
.result-bad {background: linear-gradient(120deg,#321F2B,#48252E); border: 1px solid #914B59;}
.result-good {background: linear-gradient(120deg,#12352F,#17473E); border: 1px solid #327E6B;}
.result-card h2 {margin: 7px 0; font-size: 26px;}
.footer {color: #70889B; text-align:center; font-size:12px; padding:25px 0 5px;}
</style>
""", unsafe_allow_html=True)


# ---------------- MODEL ----------------
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten()
        )
        self.classifier = nn.Sequential(
            nn.Linear(32 * 32 * 32, 64),
            nn.ReLU(),
            nn.Linear(64, 2)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CNN().to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    return model, device


@st.cache_data
def load_annotations():
    """Load original point annotations as a fallback."""
    if not ANNOTATIONS_PATH.exists():
        return {}
    with open(ANNOTATIONS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_reviewer_detections():
    """Load Reviewer 1 instance responses from CSV or Excel."""
    if not DATA_RESULTS_DIR.exists():
        return {}

    files = list(DATA_RESULTS_DIR.glob("Response EXP1 - Reviewer 1_instances.*"))
    if not files:
        return {}

    try:
        import pandas as pd
        path = files[0]
        frame = pd.read_csv(path) if path.suffix.lower() == ".csv" else pd.read_excel(path)
        frame.columns = [str(c).strip().lower() for c in frame.columns]

        required = {"uuid", "slice", "x", "y", "detected", "detected_diam"}
        if not required.issubset(frame.columns):
            return {}

        detections = {}
        for _, row in frame.iterrows():
            if str(row["detected"]).strip().lower() not in {"true", "1", "yes"}:
                continue
            try:
                patient = str(int(float(row["uuid"])))
                slice_no = str(int(float(row["slice"])))
                diameter = float(row["detected_diam"])
                x, y = float(row["x"]), float(row["y"])
            except (TypeError, ValueError):
                continue
            if diameter <= 0:
                continue
            detections[(patient, slice_no)] = {
                "patient": patient, "slice": slice_no,
                "x": x, "y": y, "diameter": diameter
            }
        return detections
    except Exception:
        return {}


def read_image(file):
    """Return a display image and optional DICOM identifiers."""
    file.seek(0)
    if file.name.lower().endswith(".dcm"):
        ds = pydicom.dcmread(file)
        arr = ds.pixel_array.astype(np.float32)
        arr -= arr.min()
        if arr.max() > 0:
            arr = arr / arr.max() * 255
        image = Image.fromarray(arr.astype(np.uint8)).convert("L")
        patient_id = str(getattr(ds, "PatientID", "")).strip()
        instance_number = str(getattr(ds, "InstanceNumber", "")).strip()
        return image, patient_id, instance_number

    return Image.open(file).convert("L"), "", ""


def predict(image, model, device):
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor()
    ])
    tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        scores = torch.softmax(model(tensor), dim=1)[0]
    return scores.cpu().numpy()


def find_annotation(uploaded_name, patient_id="", instance_number=""):
    """Match an uploaded slice to a reviewer-provided detected region."""
    detections = load_reviewer_detections()

    if patient_id and instance_number:
        try:
            key = (str(int(float(patient_id))), str(int(float(instance_number))))
            if key in detections:
                return detections[key]
        except (TypeError, ValueError):
            pass

    parts = Path(uploaded_name).stem.split("_")
    if len(parts) >= 3 and parts[0].lower() == "tampered":
        key = (parts[1], parts[2])
        if key in detections:
            return detections[key]

    # Point-only fallback: do not invent a region diameter.
    points = load_annotations()
    if uploaded_name in points:
        p = points[uploaded_name]
        return {
            "patient": str(p["patient"]), "slice": str(p["slice"]),
            "x": float(p["x"]), "y": float(p["y"]),
            "width": int(p["width"]), "height": int(p["height"]),
            "diameter": None
        }
    return None


def draw_annotation_marker(image, annotation):
    """Draw a translucent circular region using the reviewer diameter."""
    marked = image.convert("RGBA").copy()
    if annotation.get("diameter") is None:
        return marked.convert("RGB"), None, None

    original_w = int(annotation.get("width", 512))
    original_h = int(annotation.get("height", 512))
    x = int(round(float(annotation["x"]) * marked.width / original_w))
    y = int(round(float(annotation["y"]) * marked.height / original_h))
    diameter = float(annotation["diameter"])
    rx = max(1, int(round((diameter / 2) * marked.width / original_w)))
    ry = max(1, int(round((diameter / 2) * marked.height / original_h)))

    overlay = Image.new("RGBA", marked.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    bounds = (x-rx, y-ry, x+rx, y+ry)
    outline_width = max(2, int(min(marked.size) / 300))
    draw.ellipse(
        bounds,
        fill=(255, 55, 75, 65),
        outline=(255, 55, 75, 225),
        width=outline_width
    )
    result = Image.alpha_composite(marked, overlay).convert("RGB")
    return result, x, y


# ---------------- TOP NAVIGATION ----------------
st.markdown("""
<div class="topbar">
  <div class="brand">◈ CT <span>INSIGHT</span></div>
  <div style="color:#9BB0C1;font-size:12px;letter-spacing:1px;">
    DIGITAL IMAGE PROCESSING &nbsp; / &nbsp; SCAN ANALYSIS
  </div>
</div>
""", unsafe_allow_html=True)

# ---------------- HERO ----------------
st.markdown("""
<div class="hero">
    <div class="small-label">MEDICAL IMAGE INTEGRITY ANALYSIS</div>
    <h1>Examine your CT scans.</h1>
    <div class="muted">Upload a CT image and screen it for potential image tampering.</div>
</div>
""", unsafe_allow_html=True)

# ---------------- WORKSPACE ----------------
upload_col, preview_col = st.columns([0.88, 1.12], gap="large")
preview = None
patient_id = ""
instance_number = ""

with upload_col:
    st.markdown('<div class="small-label">01 / INPUT</div>', unsafe_allow_html=True)
    st.markdown("### Upload scan")
    st.markdown('<div class="muted">Select a medical image from your device.</div>', unsafe_allow_html=True)
    st.write("")

    uploaded = st.file_uploader(
        "Choose a CT image",
        type=["dcm", "png", "jpg", "jpeg"],
        label_visibility="collapsed"
    )

    if uploaded:
        st.success("Image selected successfully")
        st.caption(f"File: {uploaded.name}")
        st.caption(f"Size: {uploaded.size / 1024:.1f} KB")
    else:
        st.markdown('<div class="muted">Supported: DICOM, PNG, JPG</div>', unsafe_allow_html=True)

    st.write("")
    st.markdown('<div class="small-label">02 / PROCESS</div>', unsafe_allow_html=True)
    st.markdown("### Run analysis")
    analyze = st.button("Analyze CT scan  →", disabled=uploaded is None, use_container_width=True)

with preview_col:
    st.markdown('<div class="small-label">IMAGE WORKSPACE</div>', unsafe_allow_html=True)
    st.markdown("### Scan preview")
    if uploaded:
        try:
            preview, patient_id, instance_number = read_image(uploaded)
            st.image(preview, use_container_width=True, caption="Uploaded CT slice")
        except Exception as e:
            st.error(f"Could not read image: {e}")
    else:
        with st.container(border=True):
            st.markdown("""
            <div style="height:290px;display:flex;align-items:center;justify-content:center;text-align:center;color:#8DA5B7;">
                <div>
                    <div style="font-size:52px;color:#45D4C5;">◎</div>
                    <div style="font-size:17px;font-weight:600;color:#DCE8F0;">Scan workspace</div>
                    <div style="font-size:13px;margin-top:8px;">Your uploaded CT image will appear here</div>
                </div>
            </div>
            """, unsafe_allow_html=True)


# ---------------- ANALYSIS RESULT ----------------
if analyze and preview is not None:
    st.divider()
    st.markdown('<div class="small-label">03 / OUTPUT</div>', unsafe_allow_html=True)
    st.markdown("## Analysis report")

    if not MODEL_PATH.exists():
        st.error("Model file not found. Please train the model first.")
    else:
        try:
            with st.spinner("Processing CT image..."):
                model, device = load_model()
                scores = predict(preview, model, device)

            prediction = int(np.argmax(scores))
            confidence = float(scores[prediction]) * 100
            left_result, right_result = st.columns([1.1, 0.9])

            with left_result:
                if prediction == 1:
                    st.markdown("""
                    <div class="result-card result-bad">
                        <div class="small-label">CLASSIFICATION</div>
                        <h2 style="color:#FF929B;">⚠ Tampered</h2>
                        <div style="color:#D9B5BA;">The model classified this scan as potentially tampered.</div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown("""
                    <div class="result-card result-good">
                        <div class="small-label">CLASSIFICATION</div>
                        <h2 style="color:#69DFBD;">✓ Legitimate</h2>
                        <div style="color:#B6D8CE;">The model classified this scan as legitimate.</div>
                    </div>
                    """, unsafe_allow_html=True)

                st.metric("Model confidence", f"{confidence:.1f}%")
                st.progress(confidence / 100)

            with right_result:
                st.markdown("### Prediction breakdown")
                st.metric("Legitimate", f"{scores[0] * 100:.1f}%")
                st.metric("Tampered", f"{scores[1] * 100:.1f}%")

            if prediction == 1:
                annotation = find_annotation(uploaded.name, patient_id, instance_number)
                st.markdown("### Tampering localisation")

                if annotation:
                    marked_image, display_x, display_y = draw_annotation_marker(preview, annotation)
                    if annotation.get("diameter") is not None:
                        st.image(
                            marked_image,
                            use_container_width=True,
                            caption="Reviewer-annotated region"
                        )
                        st.success("Reviewer detection region displayed.")
                        st.caption(
                            f"Patient: {annotation['patient']}  ·  Slice: {annotation['slice']}  ·  "
                            f"Reference diameter: {annotation['diameter']:.1f} pixels"
                        )
                    else:
                        st.image(
                            marked_image,
                            use_container_width=True,
                            caption="Annotated point"
                        )
                        st.warning(
                            "Only a point annotation is available for this image; "
                            "no region diameter was supplied."
                        )
                else:
                    st.warning(
                        "No matching annotation was found for this uploaded file. "
                        "The classifier cannot independently locate tampering in an unannotated image."
                    )

            st.caption(
                f"Processing device: {device}. Experimental academic model; not for clinical diagnosis."
            )

        except Exception as e:
            st.error(f"Analysis failed: {e}")

# ---------------- FOOTER ----------------
st.markdown("""
<div class="footer">
    CT INSIGHT &nbsp; • &nbsp; DIGITAL IMAGE PROCESSING PROJECT
    <br><br>
    Experimental prototype · Not intended for clinical diagnosis
</div>
""", unsafe_allow_html=True)
