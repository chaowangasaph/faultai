import streamlit as st
from PIL import Image

from faultai.detector import YOLODetector
from faultai.embedding import EmbeddingModel
from faultai.llm import DeepSeekCloudLLM
from faultai.rag import RAGEngine
from faultai.utils import build_defect_prompt, draw_bbox, is_defect, select_target, translate_fault

WEIGHTS_PATH = "weights/best_insulator.pt"


def main():
    st.set_page_config(page_title="AI Equipment Fault Detection", layout="centered")
    st.title("🚀 AI Equipment Fault Detection System")

    # Use session_state to ensure models are loaded only once
    if "init" not in st.session_state:
        with st.spinner("📦 Initializing local core components & cloud LLM..."):
            st.session_state.embed = EmbeddingModel()
            st.session_state.rag = RAGEngine(st.session_state.embed)
            st.session_state.llm = DeepSeekCloudLLM()
            st.session_state.detector = YOLODetector(WEIGHTS_PATH)
        st.session_state.init = True
        st.success("🎉 All models ready!")

    uploaded = st.file_uploader("Upload a field image to inspect", type=["jpg", "png", "jpeg"])
    if uploaded:
        image = Image.open(uploaded)
        st.image(image, caption="Original image", use_container_width=True)

        if st.button("⚡ Start Full Intelligent Diagnostics"):
            with st.spinner("Running YOLO object detection..."):
                detections = st.session_state.detector.detect(image)

            if len(detections) == 0:
                st.warning("🔍 No fault target detected")
                return

            # Format and display on the frontend
            for idx, d in enumerate(detections):
                d["fault_type_cn"] = translate_fault(d["fault_type"])
                st.write(f"**Target {idx + 1}**: {d['fault_type_cn']} (confidence: {d['confidence']})")

            # Draw bounding boxes on the frontend
            annotated_image = draw_bbox(image.copy(), detections)
            st.image(annotated_image, caption="Detection localization result", use_container_width=True)

            # Select the highest-confidence target for RAG and LLM
            best = select_target(detections)
            best["fault_type_cn"] = translate_fault(best["fault_type"])

            # 1. Hard-coded judgment: is it a defect?
            if is_defect(best["fault_type"]):
                # 2. Defect - retrieve local RAG knowledge base
                with st.spinner("Retrieving local expert knowledge base..."):
                    query = f"{best['fault_type_cn']} fault cause maintenance recommendation"
                    context = st.session_state.rag.retrieve(query)

                # 3. Cloud DeepSeek decision generation
                with st.spinner("🧠 Requesting cloud DeepSeek-V4-Flash to generate the diagnostic report..."):
                    prompt = build_defect_prompt(best, context)
                    result = st.session_state.llm.generate(prompt)

                # 4. Display results on the dashboard
                st.markdown("---")
                st.subheader("📋 Intelligent Diagnostic Report (powered by DeepSeek)")
                st.info(result)

                with st.expander("📚 View matched local expert opinions"):
                    for doc in context:
                        st.write(doc)
            else:
                st.success(f"✅ Detection result: {best['fault_type_cn']} - normal equipment, no maintenance required")


if __name__ == "__main__":
    main()
