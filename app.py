
import streamlit as st
import pandas as pd
import plotly.express as px
from PIL import Image
from transformers import pipeline

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="AI Smart Agriculture",
    page_icon="🌱",
    layout="wide"
)

# ---------------- CUSTOM DESIGN ----------------
st.markdown("""
<style>
.stApp {
    background-color: #f3f8f1;
}
[data-testid="stSidebar"] {
    background-color: #123c2b;
}
[data-testid="stSidebar"] * {
    color: white !important;
}
.main-title {
    font-size: 38px;
    font-weight: bold;
    color: #155b38;
}
.subtitle {
    color: #607d68;
    font-size: 16px;
}
.metric-card {
    background: white;
    padding: 20px;
    border-radius: 12px;
    border-left: 5px solid #27834e;
    box-shadow: 0 2px 8px #00000010;
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD AI MODEL ----------------
MODEL_NAME = "linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification"

@st.cache_resource
def load_model():
    return pipeline(
        "image-classification",
        model=MODEL_NAME,
        device=-1
    )

# ---------------- SESSION HISTORY ----------------
if "history" not in st.session_state:
    st.session_state.history = []

# ---------------- DISEASE INFORMATION ----------------
def get_information(label):
    name = label.replace("___", " - ").replace("_", " ")
    lower = name.lower()

    if "healthy" in lower:
        return (
            "Healthy Plant",
            "The model classified this leaf as healthy.",
            "Continue regular plant care and monitoring."
        )

    return (
        "Possible Disease Detected",
        "The model identified a possible plant disease: " + name,
        "Remove affected plant material only after expert confirmation. "
        "Monitor nearby plants and seek advice from an agricultural expert."
    )

# ---------------- SIDEBAR ----------------
st.sidebar.title("🌱 SMART AGRICULTURE")
st.sidebar.caption("AI Plant Health Assistant")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard",
        "Disease Detection",
        "Prediction History",
        "Analytics",
        "About Project"
    ]
)

st.sidebar.markdown("---")
st.sidebar.info("Computer Vision | Deep Learning | AI")

# ---------------- DASHBOARD ----------------
if page == "Dashboard":

    st.markdown(
        '<div class="main-title">🌿 AI Smart Agriculture System</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="subtitle">Intelligent Plant Disease Classification Dashboard</div>',
        unsafe_allow_html=True
    )

    st.markdown("---")

    total = len(st.session_state.history)
    healthy = sum(
        1 for x in st.session_state.history
        if "healthy" in x["Prediction"].lower()
    )
    disease = total - healthy

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Predictions", total)
    c2.metric("Healthy Results", healthy)
    c3.metric("Possible Diseases", disease)

    st.markdown("## 🌾 Welcome to Smart Agriculture")

    st.write("""
    This project uses Artificial Intelligence and Computer Vision
    to classify plant leaf images into different health and disease
    categories.

    Upload a leaf image and let the trained AI model analyze it.
    """)

    a, b = st.columns(2)

    with a:
        st.markdown("### 🔍 Disease Detection")
        st.write("Upload plant leaf images for AI classification.")

    with b:
        st.markdown("### 📊 Smart Analytics")
        st.write("View prediction history and graphical analysis.")

    st.success("Select Disease Detection from the sidebar to begin.")

# ---------------- DISEASE DETECTION ----------------
elif page == "Disease Detection":

    st.title("🔬 Plant Disease Detection")
    st.write("Upload a clear image of a single plant leaf.")

    uploaded_file = st.file_uploader(
        "Choose a Leaf Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file:

        image = Image.open(uploaded_file).convert("RGB")

        left, right = st.columns(2)

        with left:
            st.image(image, caption="Uploaded Leaf Image",
                     use_container_width=True)

        with right:
            st.markdown("### Image Information")
            st.write("Format:", uploaded_file.type)
            st.write("Image Size:", image.size)

        if st.button("🔍 Analyze Plant Image", type="primary"):

            try:
                with st.spinner("AI model is analyzing your image..."):

                    classifier = load_model()
                    results = classifier(
                        image.resize((224, 224)),
                        top_k=3
                    )

                best = results[0]
                label = best["label"]
                confidence = best["score"] * 100

                st.markdown("---")
                st.subheader("📋 AI Prediction Result")

                st.metric("Prediction Confidence",
                          f"{confidence:.2f}%")

                st.write("**Model Classification:**", label)

                if "healthy" in label.lower():
                    st.success("🌿 Model classified this leaf as HEALTHY")
                else:
                    st.warning("⚠️ Possible plant disease classification")

                title, description, advice = get_information(label)

                st.markdown("### 🌱 Result Information")
                st.write("**Category:**", title)
                st.write(description)
                st.write("**General Care Guidance:**", advice)

                st.markdown("### Top 3 Model Predictions")

                chart_data = pd.DataFrame({
                    "Class": [r["label"] for r in results],
                    "Confidence (%)": [
                        r["score"] * 100 for r in results
                    ]
                })

                fig = px.bar(
                    chart_data,
                    x="Confidence (%)",
                    y="Class",
                    orientation="h",
                    color="Confidence (%)",
                    title="Top 3 Classification Results"
                )

                st.plotly_chart(fig, use_container_width=True)

                st.session_state.history.append({
                    "Prediction": label,
                    "Confidence": round(confidence, 2)
                })

                st.caption(
                    "Results are educational predictions, not a "
                    "confirmed agricultural diagnosis."
                )

            except Exception as e:
                st.error("Model could not process the image.")
                st.exception(e)

# ---------------- HISTORY ----------------
elif page == "Prediction History":

    st.title("📁 Prediction History")

    if st.session_state.history:

        df = pd.DataFrame(st.session_state.history)
        st.dataframe(df, use_container_width=True)

        csv = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download History CSV",
            csv,
            "prediction_history.csv",
            "text/csv"
        )

        if st.button("Clear History"):
            st.session_state.history = []
            st.rerun()

    else:
        st.info("No predictions available yet. Analyze a leaf image first.")

# ---------------- ANALYTICS ----------------
elif page == "Analytics":

    st.title("📊 Agriculture Analytics")

    if st.session_state.history:

        df = pd.DataFrame(st.session_state.history)

        healthy_count = sum(
            1 for x in df["Prediction"]
            if "healthy" in x.lower()
        )

        disease_count = len(df) - healthy_count

        chart_df = pd.DataFrame({
            "Category": ["Healthy", "Possible Disease"],
            "Count": [healthy_count, disease_count]
        })

        fig = px.pie(
            chart_df,
            names="Category",
            values="Count",
            title="Prediction Distribution",
            hole=0.4
        )

        st.plotly_chart(fig, use_container_width=True)

        fig2 = px.bar(
            df,
            y="Confidence",
            title="Prediction Confidence Analysis",
            labels={"Confidence": "Confidence (%)"}
        )

        st.plotly_chart(fig2, use_container_width=True)

    else:
        st.info("Analyze some plant images to generate analytics.")

# ---------------- ABOUT ----------------
elif page == "About Project":

    st.title("ℹ️ About AI Smart Agriculture")

    st.write("""
    AI Smart Agriculture is a Computer Vision project designed
    to classify plant leaf diseases using Deep Learning.

    **Technologies Used:**
    - Python
    - Streamlit
    - OpenCV (planned image processing extension)
    - MobileNetV2
    - Hugging Face Transformers
    - Pandas
    - Plotly

    **AI Method:**
    Image Classification using a pretrained,
    fine-tuned MobileNetV2 model.

    **Dataset:**
    PlantVillage dataset.
    """)

    st.info(
        "This application is an educational prototype. "
        "Real-world plant disease decisions require expert verification."
    )

st.sidebar.markdown("---")
st.sidebar.caption("AI Smart Agriculture System | CV Project")
