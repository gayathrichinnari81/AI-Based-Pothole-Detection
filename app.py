import io, json, tempfile
from pathlib import Path
import pandas as pd
import streamlit as st
from PIL import Image
from src.detection import load_model, detect_image, detect_video

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Pothole Detection", page_icon="🛣️", layout="wide")
model_cache = st.cache_resource(load_model)
page = st.sidebar.radio("Menu", ["Home", "Project Info", "Image Detection",
                                 "Video Detection", "Model Performance"])
conf = st.sidebar.slider("Confidence threshold", 0.05, 0.95, 0.25)

def get_model():
    try:
        return model_cache()
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()

if page == "Home":
    st.title("🛣️ AI-Based Pothole Detection")
    st.write("Upload a road image or video to find potholes using YOLOv8.")
elif page == "Project Info":
    st.title("Project Information")
    st.markdown((ROOT / "docs/project_report.md").read_text(encoding="utf-8"))
elif page == "Image Detection":
    st.title("Image Detection")
    up = st.file_uploader("Road image", ["jpg", "jpeg", "png"])
    if up:
        img, rows = detect_image(get_model(), Image.open(up).convert("RGB"), conf)
        st.image(img)
        st.metric("Potholes detected", len(rows))
        st.dataframe(pd.DataFrame(rows))
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, "PNG")
        st.download_button("Download result", buf.getvalue(), "detected.png", "image/png")
elif page == "Video Detection":
    st.title("Video Detection")
    up = st.file_uploader("Road video", ["mp4", "avi", "mov"])
    if up and st.button("Detect potholes"):
        model = get_model()
        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d) / f"in{Path(up.name).suffix}", Path(d) / "out.mp4"
            src.write_bytes(up.getvalue())
            bar = st.progress(0.0)
            st.session_state.video_info = detect_video(model, src, dst, conf, bar.progress)
            st.session_state.video = dst.read_bytes()
    if "video" in st.session_state:
        st.video(st.session_state.video)
        st.write(st.session_state.video_info)
        st.download_button("Download video", st.session_state.video, "detected.mp4", "video/mp4")
else:
    st.title("Model Performance")
    f = ROOT / "results/metrics.json"
    if not f.exists():
        st.info("No results yet. Train, then run: python -m src.evaluation")
    else:
        for col, (k, v) in zip(st.columns(5), json.loads(f.read_text()).items()):
            col.metric(k, f"{v:.3f}")
        for pic in ("results.png", "evaluation/confusion_matrix.png"):
            if (ROOT / "results" / pic).exists():
                st.image(str(ROOT / "results" / pic))
