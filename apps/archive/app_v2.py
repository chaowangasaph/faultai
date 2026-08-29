import os

import streamlit as st
import torch
from PIL import Image

from faultai.device import device
from faultai.detector import YOLODetector
from faultai.embedding import EmbeddingModel
from faultai.llm import TransformersLLM
from faultai.utils import build_fault_prompt, draw_bbox, translate_fault

IMAGE_FOLDER = "data/images"
WEIGHTS_PATH = "weights/best_insulator.pt"

LLM_SYSTEM_PROMPT = (
    "You are a professional industrial equipment maintenance expert. Output only the final result. "
    "Never output the prompt, rules, requirements, or a restatement of the question. "
    "Stop immediately after outputting the risk level."
)


def load_image_list():
    if not os.path.exists(IMAGE_FOLDER):
        os.makedirs(IMAGE_FOLDER)
    return [f for f in os.listdir(IMAGE_FOLDER) if f.lower().endswith(("jpg", "jpeg", "png"))]


def generate_advice(detections):
    """Generate maintenance advice for the highest-confidence detection."""
    best_det = max(detections, key=lambda x: x["confidence"])
    prompt = build_fault_prompt(best_det)
    advice = st.session_state.llm_model.generate(prompt)
    return advice, prompt


def image_detection_ui():
    st.header("🔧 Equipment Fault Detection")
    images = load_image_list()
    if len(images) == 0:
        st.warning("The images folder contains no images")
        return

    selected_image = st.selectbox("Select an image to inspect:", images)
    if st.button("Start Fault Detection"):
        image = Image.open(os.path.join(IMAGE_FOLDER, selected_image))
        st.subheader("Original image")
        st.image(image, use_column_width=True)

        with st.spinner("AI is detecting..."):
            detections = st.session_state.detector.detect(image)
        if len(detections) == 0:
            st.warning("No fault target detected")
            return

        st.subheader("Detection results")
        for det in detections:
            det["fault_type_cn"] = translate_fault(det["fault_type"])
            st.write(f"Type: {det['fault_type_cn']} | Confidence: {det['confidence']}")

        bbox_image = draw_bbox(image.copy(), detections)
        st.subheader("Fault location")
        st.image(bbox_image, use_column_width=True)

        st.subheader("AI Maintenance Recommendation")
        advice, prompt = generate_advice(detections)
        st.write(advice)
        with st.expander("LLM prompt"):
            st.code(prompt)


def upload_ui():
    st.header("📂 Upload Detection Image")
    uploaded_file = st.file_uploader("Select the image to inspect", type=["jpg", "jpeg", "png"])
    if uploaded_file:
        image = Image.open(uploaded_file)
        st.image(image)

        if st.button("Start Detection"):
            with st.spinner("AI analyzing..."):
                detections = st.session_state.detector.detect(image)
            if len(detections) == 0:
                st.warning("No target detected")
                return

            for det in detections:
                det["fault_type_cn"] = translate_fault(det["fault_type"])
                st.write(f"Type: {det['fault_type_cn']} | Confidence: {det['confidence']}")

            bbox_image = draw_bbox(image.copy(), detections)
            st.image(bbox_image)

            st.subheader("Maintenance Recommendation")
            advice, _ = generate_advice(detections)
            st.write(advice)


def streamlit_app():
    st.set_page_config(page_title="AI Equipment Fault Detection System", layout="wide")
    st.title("🚀 AI Equipment Fault Detection and Intelligent Diagnostics System")

    st.sidebar.title("System Info")
    st.sidebar.write("LLM: Qwen2.5-7B")
    st.sidebar.write("Embedding model: BGE-small")
    st.sidebar.write("Detection model: YOLOv8")
    st.sidebar.write(f"Acceleration device: {device}")

    if "initialized" not in st.session_state:
        with st.spinner("Loading AI models..."):
            st.session_state.embedding_model = EmbeddingModel()
            st.session_state.llm_model = TransformersLLM(
                model_name="Qwen/Qwen2.5-7B-Instruct",
                device=device,
                torch_dtype=torch.float32,
                system_prompt=LLM_SYSTEM_PROMPT,
                max_new_tokens=256,
            )
            st.session_state.detector = YOLODetector(WEIGHTS_PATH)
        st.session_state.initialized = True

    tab1, tab2 = st.tabs(["📷 Image Library Detection", "📂 Upload Image Detection"])
    with tab1:
        image_detection_ui()
    with tab2:
        upload_ui()


if __name__ == "__main__":
    streamlit_app()
