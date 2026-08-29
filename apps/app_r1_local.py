import streamlit as st
from PIL import Image

from faultai.detector import MultiYOLODetector
from faultai.embedding import EmbeddingModel
from faultai.llm import OllamaLLM
from faultai.rag import RAGEngine
from faultai.utils import build_defect_prompt, draw_bbox, is_defect, select_target, translate_fault

APP_TITLE = "Local Safety Defect Intelligent Diagnostics"
APP_SUBTITLE = "RTX A6000 48G + DeepSeek-R1:7B local offline private architecture"


def main():
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    st.title("🎛️ Industrial Edge-side AI Equipment Fault Detection and Knowledge-enhanced Diagnostic System")
    st.subheader(f"—— {APP_SUBTITLE}")

    # Singleton initialization to avoid re-loading models and exhausting VRAM on page refresh
    if "init" not in st.session_state:
        with st.spinner("📦 Scheduling YOLO, BGE embedding model, and DeepSeek onto RTX A6000 VRAM..."):
            st.session_state.embed = EmbeddingModel()
            st.session_state.rag = RAGEngine(st.session_state.embed)
            st.session_state.llm = OllamaLLM()
            st.session_state.detector = MultiYOLODetector()
        st.session_state.init = True
        if "default" in st.session_state.detector.models:
            st.sidebar.warning("No dedicated weights found, running the YOLO default sample model")
        else:
            st.sidebar.success("💡 RTX A6000 VRAM scheduling complete, system is fully offline and secure.")

    # Frontend layout: two columns
    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("### 📥 Data Input")
        uploaded = st.file_uploader("Upload field inspection photo", type=["jpg", "png", "jpeg"])
        if uploaded:
            image = Image.open(uploaded)
            st.image(image, caption="Original input image", use_container_width=True)

    with col2:
        st.markdown("### ⚡ Real-time Diagnostics Panel")
        if uploaded and st.button("🚀 Run Full Autonomous Intelligent Diagnostics"):
            # 1. Run YOLO detection (auto-classify equipment type, use only matching model)
            with st.spinner("Identifying equipment type and localizing targets..."):
                detections, detected_type = st.session_state.detector.detect(image)

            if not detections or detected_type is None:
                st.warning("🔍 No obvious equipment defect or component anomaly found")
                return

            st.info(f"📌 Detected equipment type: **{detected_type}**")

            # Convert to display names
            for d in detections:
                d["fault_type_cn"] = translate_fault(d["fault_type"])

            # Render annotation on the frontend
            annotated_image = draw_bbox(image.copy(), detections)
            st.image(annotated_image, caption="A6000 real-time vision rendering result", use_container_width=True)

            # Extract the highest-confidence target and send to the LLM
            best_target = select_target(detections)

            # 2. Hard-coded judgment: is it a defect?
            if is_defect(best_target["fault_type"]):
                # 3. Defect - local RAG semantic retrieval
                with st.spinner("Retrieving local procedure knowledge base..."):
                    query = f"{best_target['fault_type_cn']} cause maintenance recommendation"
                    context_docs = st.session_state.rag.retrieve(query)

                # 4. A6000-driven DeepSeek-R1 generates diagnostic report
                with st.spinner("🧠 DeepSeek-R1-7B is reasoning offline..."):
                    prompt = build_defect_prompt(best_target, context_docs)
                    final_answer, thinking = st.session_state.llm.generate(prompt)

                # 5. Display results on the dashboard
                st.success("Diagnostics complete!")

                if thinking:
                    with st.expander("🧐 View DeepSeek-R1 local thinking process"):
                        st.text(thinking)

                st.markdown("#### 📋 Final Equipment Intelligent Diagnostic Opinion")
                st.info(final_answer)

                with st.expander("📚 View the original local expert procedures retrieved for this case"):
                    for doc in context_docs:
                        st.write(doc)
            else:
                st.success(f"✅ Detection result: {best_target['fault_type_cn']} - normal equipment, no maintenance required")


if __name__ == "__main__":
    main()
