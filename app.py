
import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np
import torch

from PIL import Image
from transformers import AutoModelForImageClassification

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Smart Agriculture System",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_NAME = "linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification"

# ==========================================
# 2. CUSTOM CSS
# ==========================================

st.markdown("""
<style>
.stApp {
    background-color: #f1f7f0;
}
[data-testid="stSidebar"] {
    background-color: #123c2b;
}
[data-testid="stSidebar"] * {
    color: white !important;
}
.main-title {
    color: #17623a;
    font-size: 36px;
    font-weight: 800;
}
.subtitle {
    color: #66816b;
    font-size: 16px;
}
div[data-testid="stMetric"] {
    background: white;
    padding: 18px;
    border-radius: 12px;
    border-left: 5px solid #27834e;
}
.stButton button {
    background-color: #17623a;
    color: white;
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# 3. LOAD TRAINED AI MODEL
# ==========================================

@st.cache_resource
def load_model():
    model = AutoModelForImageClassification.from_pretrained(
        MODEL_NAME
    )
    model.eval()
    return model

# ==========================================
# 4. IMAGE PREPROCESSING
# ==========================================

def preprocess_image(image):

    image = image.convert("RGB")

    width, height = image.size

    # Resize shortest side to 256
    if width < height:
        new_width = 256
        new_height = int(height * 256 / width)
    else:
        new_height = 256
        new_width = int(width * 256 / height)

    image = image.resize(
        (new_width, new_height),
        Image.Resampling.BILINEAR
    )

    # Center crop 224 x 224
    left = (new_width - 224) // 2
    top = (new_height - 224) // 2

    image = image.crop((
        left, top, left + 224, top + 224
    ))

    # Normalize image
    array = np.asarray(image).astype(np.float32) / 255.0
    array = (array - 0.5) / 0.5

    tensor = torch.from_numpy(array)
    tensor = tensor.permute(2, 0, 1).unsqueeze(0)

    return tensor

# ==========================================
# 5. DISEASE INFORMATION
# ==========================================

def get_information(label):

    name = label.replace("___", " - ").replace("_", " ")

    if "healthy" in label.lower():

        return (
            "Healthy Plant",
            "The AI model classified this leaf as healthy.",
            "Continue regular watering, sunlight and plant monitoring."
        )

    return (
        "Possible Disease Detected",
        "The AI model identified a possible disease: " + name,
        "Monitor the plant and nearby crops. Seek advice from an "
        "agricultural expert before applying any treatment."
    )

# ==========================================
# 6. SESSION HISTORY
# ==========================================

if "history" not in st.session_state:
    st.session_state.history = []

# ==========================================
# 7. SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("🌱 SMART AGRICULTURE")
st.sidebar.caption("AI Plant Health Assistant")

page = st.sidebar.radio(
    "MAIN MENU",
    [
        "Dashboard",
        "Disease Detection",
        "Prediction History",
        "Analytics",
        "About Project"
    ]
)

st.sidebar.markdown("---")
st.sidebar.write("Computer Vision")
st.sidebar.write("Deep Learning")
st.sidebar.write("Plant Disease AI")

st.sidebar.markdown("---")
st.sidebar.caption("AI Smart Agriculture System")

# ==========================================
# 8. DASHBOARD
# ==========================================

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

    possible_disease = total - healthy

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Predictions", total)
    c2.metric("Healthy Results", healthy)
    c3.metric("Possible Diseases", possible_disease)

    st.markdown("## 🌾 Welcome to Smart Agriculture")

    st.write("""
    AI Smart Agriculture is a Computer Vision project that
    uses a trained Deep Learning model to classify plant leaf images.

    Upload a plant leaf image and get an AI-generated classification.
    """)

    a, b = st.columns(2)

    with a:
        st.markdown("### 🔍 Disease Detection")
        st.write("Upload a leaf image and analyze its condition.")

    with b:
        st.markdown("### 📊 Analytics")
        st.write("Explore prediction history and graphical results.")

    st.success("Select Disease Detection from the sidebar to start.")

# ==========================================
# 9. DISEASE DETECTION
# ==========================================

elif page == "Disease Detection":

    st.title("🔬 Plant Disease Detection")

    st.write(
        "Upload a clear image of a single plant leaf."
    )

    uploaded_file = st.file_uploader(
        "Choose Plant Leaf Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file:

        image = Image.open(uploaded_file).convert("RGB")

        left, right = st.columns(2)

        with left:
            st.image(
                image,
                caption="Uploaded Plant Leaf",
                use_container_width=True
            )

        with right:
            st.markdown("### Image Information")
            st.write("Format:", uploaded_file.type)
            st.write("Image Size:", image.size)

        if st.button("🔍 Analyze Plant Image", type="primary"):

            try:

                with st.spinner(
                    "Loading AI model and analyzing image..."
                ):

                    model = load_model()

                    tensor = preprocess_image(image)

                    with torch.no_grad():
                        outputs = model(pixel_values=tensor)

                        probabilities = torch.softmax(
                            outputs.logits, dim=1
                        )[0]

                    scores, indices = torch.topk(
                        probabilities, k=3
                    )

                    results = []

                    for score, index in zip(
                        scores.tolist(),
                        indices.tolist()
                    ):

                        label = model.config.id2label.get(
                            index,
                            model.config.id2label.get(
                                str(index), str(index)
                            )
                        )

                        results.append({
                            "label": label,
                            "score": score
                        })

                # Best prediction
                best = results[0]

                label = best["label"]
                confidence = best["score"] * 100

                st.markdown("---")
                st.subheader("📋 AI Prediction Results")

                st.metric(
                    "Prediction Confidence",
                    f"{confidence:.2f}%"
                )

                st.write("**Model Classification:**", label)

                if "healthy" in label.lower():
                    st.success("🌿 Model classified this leaf as HEALTHY")
                else:
                    st.warning("⚠️ Possible Plant Disease Detected")

                title, description, advice = get_information(label)

                st.markdown("### 🌱 Disease Information")

                st.write("**Category:**", title)
                st.write(description)

                st.markdown("### 💡 General Care Guidance")
                st.info(advice)

                # Top predictions graph
                st.markdown("### 📊 Top 3 AI Predictions")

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
                    title="Top 3 Classification Results",
                    color="Confidence (%)"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                # Save history
                st.session_state.history.append({
                    "Prediction": label,
                    "Confidence": round(confidence, 2)
                })

                st.success("Prediction completed successfully!")

                st.caption(
                    "Educational AI prediction only. "
                    "This result is not a confirmed agricultural diagnosis."
                )

            except Exception as e:

                st.error("AI model could not process the image.")

                st.code(str(e))

# ==========================================
# 10. PREDICTION HISTORY
# ==========================================

elif page == "Prediction History":

    st.title("📁 Prediction History")

    if st.session_state.history:

        df = pd.DataFrame(st.session_state.history)

        st.dataframe(
            df,
            use_container_width=True
        )

        csv = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇️ Download History CSV",
            csv,
            "plant_prediction_history.csv",
            "text/csv"
        )

        if st.button("Clear History"):

            st.session_state.history = []
            st.rerun()

    else:

        st.info(
            "No predictions available. "
            "Analyze a plant image first."
        )

# ==========================================
# 11. ANALYTICS
# ==========================================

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
            "Category": [
                "Healthy",
                "Possible Disease"
            ],
            "Count": [
                healthy_count,
                disease_count
            ]
        })

        fig = px.pie(
            chart_df,
            names="Category",
            values="Count",
            title="Prediction Distribution",
            hole=0.4
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        fig2 = px.bar(
            df,
            x="Prediction",
            y="Confidence",
            title="Prediction Confidence Analysis"
        )

        st.plotly_chart(
            fig2,
            use_container_width=True
        )

    else:

        st.info(
            "Analyze plant images to generate analytics."
        )

# ==========================================
# 12. ABOUT PROJECT
# ==========================================

elif page == "About Project":

    st.title("ℹ️ About AI Smart Agriculture")

    st.write("""
    AI Smart Agriculture is a Computer Vision project
    designed to classify plant leaf diseases using Deep Learning.

    ### Technologies Used

    - Python
    - Streamlit
    - PyTorch
    - MobileNetV2
    - Hugging Face Transformers
    - NumPy
    - Pandas
    - Plotly
    - Pillow

    ### Computer Vision Techniques

    - Image Upload
    - Image Resizing
    - Image Cropping
    - Image Normalization
    - Deep Learning Classification

    ### Dataset

    PlantVillage dataset with 38 plant disease
    and healthy leaf categories.

    ### AI Model

    Fine-tuned MobileNetV2 image classification model.
    """)

    st.info(
        "This project is an educational prototype. "
        "AI predictions should be verified by an agricultural expert."
    )

# ==========================================
# 13. FOOTER
# ==========================================

st.markdown("---")

st.markdown(
    "<center>🌱 AI Smart Agriculture System | Computer Vision Project</center>",
    unsafe_allow_html=True
)

