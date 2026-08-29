import streamlit as st
from PIL import Image

from faultai.detector import YOLODetector
from faultai.embedding import EmbeddingModel
from faultai.llm import deepseek_v3_local_llm
from faultai.rag import RAGEngine
from faultai.utils import build_defect_prompt, draw_bbox, translate_fault

WEIGHTS_PATH = "weights/best_insulator.pt"


def main():
    st.title("🚀 AI Equipment Fault Detection")

    if "init" not in st.session_state:
        with st.spinner("Loading models..."):
            st.session_state.embed = EmbeddingModel()
            st.session_state.rag = RAGEngine(st.session_state.embed)
            st.session_state.llm = deepseek_v3_local_llm()
            st.session_state.detector = YOLODetector(WEIGHTS_PATH)
        st.session_state.init = True

    uploaded = st.file_uploader("Upload an image", type=["jpg", "png"])
    if uploaded:
        image = Image.open(uploaded)
        st.image(image)

        if st.button("Start Detection"):
            detections = st.session_state.detector.detect(image)

            if len(detections) == 0:
                st.warning("No target detected")
                return

            # Display only the fault type and confidence (no bbox coordinates)
            for idx, d in enumerate(detections):
                d["fault_type_cn"] = translate_fault(d["fault_type"])
                st.write(f"Fault {idx + 1}: {d['fault_type_cn']}, confidence: {d['confidence']}")

            st.image(draw_bbox(image.copy(), detections))

            best = max(detections, key=lambda x: x["confidence"])
            best["fault_type_cn"] = translate_fault(best["fault_type"])

            # RAG
            query = f"{best['fault_type_cn']} fault cause maintenance recommendation"
            context = st.session_state.rag.retrieve(query)

            prompt = build_defect_prompt(best, context)
            result = st.session_state.llm.generate(prompt)

            st.subheader("Diagnostic result")
            st.write(result)

            with st.expander("Expert opinion"):
                st.write(context)


if __name__ == "__main__":
    main()
