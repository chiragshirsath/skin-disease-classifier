# app.py

import warnings
warnings.filterwarnings("ignore", message="coroutine 'expire_cache' was never awaited")
warnings.filterwarnings("ignore", category=RuntimeWarning, module=r"streamlit.*")

# Suppress C++ noise when importing torch
import os, sys
class _suppress_stderr:
    def __enter__(self):
        self.devnull = os.open(os.devnull, os.O_RDWR)
        self.old_stderr = os.dup(2)
        os.dup2(self.devnull, 2)
    def __exit__(self, exc_type, exc, tb):
        os.dup2(self.old_stderr, 2)
        os.close(self.devnull)
        os.close(self.old_stderr)

with _suppress_stderr():
    import torch

import streamlit as st
from PIL import Image
import pandas as pd
import io

from model import CNNArch, SKIN_DISEASES, load_model, predict_skin_disease


st.set_page_config(
    page_title="Skin Disease Prediction",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        color: #2E86AB;
        text-align: center;
        margin-bottom: 0.5rem;
        font-weight: 700;
    }
    .sub-header {
        font-size: 1rem;
        color: #A23B72;
        text-align: center;
        margin-bottom: 1rem;
    }
    .prediction-box {
        background-color: #f8fafc;
        padding: 1rem;
        border-radius: 12px;
        border: 2px solid #2E86AB;
        margin: 0.8rem 0;
        box-shadow: 0 2px 8px rgba(46, 134, 171, 0.1);
        color: #1f2937;
    }
    .prediction-box h4 {
        color: #1e40af;
        margin-top: 0;
        margin-bottom: 0.5rem;
    }
    .prediction-box p {
        margin: 0.25rem 0;
        font-size: 1rem;
    }
    .disease-info {
        background-color: #ffffff;
        padding: 1rem;
        border-radius: 12px;
        margin: 0.8rem 0;
        border: 1px solid #e5e7eb;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
        color: #111827;
    }
    .disease-info h3, .disease-info h4 { color: #0f766e; margin-top: 0; }
    .disease-info p { margin: 0.25rem 0; line-height: 1.5; }
    .muted { color: #6b7280; }
    .analysis-section {
        background-color: #f9fafb;
        padding: 1rem;
        border-radius: 8px;
        border: 1px solid #e5e7eb;
        margin: 0.5rem 0;
    }
    .metric-container {
        background-color: #f3f4f6;
        padding: 0.75rem;
        border-radius: 8px;
        border: 2px solid #3b82f6;
        margin: 0.5rem 0;
        color: #1f2937;
        font-weight: 600;
        text-align: center;
    }
    .metric-container strong {
        color: #1e40af;
        font-size: 1.1rem;
    }
</style>
""", unsafe_allow_html=True)


DISEASE_INFO = {
    "Actinic Keratosis": {
        "description": "A precancerous skin condition caused by sun damage",
        "symptoms": "Rough, scaly patches on sun-exposed areas",
        "treatment": "Cryotherapy, topical medications, or surgical removal"
    },
    "Basal Cell Carcinoma": {
        "description": "The most common type of skin cancer",
        "symptoms": "Pearly or waxy bump, flat flesh-colored lesion",
        "treatment": "Surgical removal, Mohs surgery, or radiation therapy"
    },
    "blue naevus": {
        "description": "A benign mole with blue to blue-gray appearance due to deep pigment",
        "symptoms": "Small, well-defined blue papule, typically stable over time",
        "treatment": "Observation; excision if changing, symptomatic, or uncertain"
    },
    "Dermatofibroma": {
        "description": "Common benign fibrous skin nodule, often on legs/arms",
        "symptoms": "Firm papule that dimples with lateral pressure (dimple sign)",
        "treatment": "None unless symptomatic; shave or excision if desired"
    },
    "Elastosis Perforans Serpiginosa": {
        "description": "Rare disorder with transepidermal elimination of elastic fibers",
        "symptoms": "Grouped papules forming annular/serpiginous patterns",
        "treatment": "Topicals (retinoids), cryotherapy, laser; variable response"
    },
    "lentigo maligna": {
        "description": "Melanoma in situ on chronically sun-exposed skin (often face)",
        "symptoms": "Slowly enlarging, variably pigmented, asymmetric macule in elderly",
        "treatment": "Excision or Mohs surgery; close dermatologic follow-up"
    },
    "Melanocytic Nevus": {
        "description": "Common benign mole formed by clusters of melanocytes",
        "symptoms": "Uniform color, symmetric borders, stable size over time",
        "treatment": "Observation; excision if atypical changes or irritation"
    },
    "Melanoma": {
        "description": "The most serious type of skin cancer",
        "symptoms": "Mole that changes in size, color, or shape",
        "treatment": "Surgical removal, immunotherapy, or targeted therapy"
    },
    "Nevus Sebaceus": {
        "description": "Congenital hamartoma of sebaceous glands, often scalp/face",
        "symptoms": "Yellowish, hairless plaque becoming verrucous at puberty",
        "treatment": "Observation; consider excision for cosmesis or secondary tumors"
    },
    "Pigmented Benign Keratosis": {
        "description": "Umbrella term overlapping with pigmented seborrheic keratosis",
        "symptoms": "Well-circumscribed, waxy, 'stuck-on' brown to black papules",
        "treatment": "Cryotherapy, curettage, or reassurance if asymptomatic"
    },
    "seborrheic keratosis": {
        "description": "Very common benign epidermal tumor in adults",
        "symptoms": "Waxy, 'stuck-on', verrucous papules/plaques; variable pigmentation",
        "treatment": "Cryotherapy, curettage, shave removal if irritated or for cosmesis"
    },
    "squamous cell carcinoma": {
        "description": "Second most common skin cancer derived from keratinocytes",
        "symptoms": "Keratinized nodule or non-healing ulcer on sun-exposed skin",
        "treatment": "Surgical excision or Mohs; consider radiation for select cases"
    },
    "Vascular Lesion": {
        "description": "Benign vascular proliferations such as hemangiomas or angiomas",
        "symptoms": "Red to purple papules/macules; blanching; may bleed if traumatized",
        "treatment": "Observation; laser or excision if symptomatic or cosmetic concern"
    },
}


@st.cache_resource
def load_trained_model():
    model_path = "best_model.pt"
    if not os.path.exists(model_path):
        st.error(f"Model file not found at {model_path}. Please add 'best_model.pt'")
        return None, None
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = load_model(model_path, device=device)
        return model, device
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None


def ensure_session_state():
    if "history" not in st.session_state:
        st.session_state["history"] = []
    if "page" not in st.session_state:
        st.session_state["page"] = "Prediction"
    if "show_camera" not in st.session_state:
        st.session_state["show_camera"] = False


def prediction_page(model, device):
    st.header("🖼️ Upload Image for Prediction")

    uploaded_file = st.file_uploader(
        "Choose an image file",
        type=['jpg', 'jpeg', 'png', 'bmp'],
        help="Upload a clear image of the skin lesion",
        key="image_uploader"
    )

    cam = None
    with st.expander("Camera (optional)"):
        col_a, col_b = st.columns([1, 3])
        with col_a:
            if st.button("📷 Open Camera"):
                st.session_state["show_camera"] = True
            if st.button("❌ Close Camera"):
                st.session_state["show_camera"] = False
        with col_b:
            if st.session_state.get("show_camera", False):
                cam = st.camera_input("Take a photo", key="camera_input")

    image = None
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert('RGB')
    elif cam is not None:
        image = Image.open(cam).convert('RGB')

    if image is not None:
        col1, col2 = st.columns([1, 1])
        with col1:
            st.subheader("📸 Input Image")
            st.image(image, caption="Uploaded / Captured Image", use_container_width=True)

        with col2:
            st.markdown("### 🔍 Analysis")
            st.markdown("---")
            with st.spinner("Analyzing image..."):
                try:
                    result = predict_skin_disease(image, model, device)

                    st.markdown(f"""
                    <div class="analysis-section">
                        <div class="prediction-box">
                            <h4>Prediction Result</h4>
                            <p><strong>Predicted Disease:</strong> <span style='color:#2563eb;font-weight:600;'>{result['predicted_class']}</span></p>
                            <p><strong>Confidence:</strong> {result['confidence']:.2%}</p>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                    st.markdown(f"""
                    <div class="metric-container">
                        <strong>Confidence Level:</strong><br>
                        <span style="font-size: 1.5rem; color: #1e40af;">{result['confidence']*100:.1f}%</span>
                    </div>
                    """, unsafe_allow_html=True)
                    st.progress(result['confidence'])

                    st.markdown("### 📊 Top 5 Probabilities")
                    st.markdown("---")
                    prob_data = list(zip(SKIN_DISEASES, result['all_probabilities']))
                    prob_data.sort(key=lambda x: x[1], reverse=True)
                    df = pd.DataFrame(prob_data[:5], columns=["Disease", "Probability"])
                    df["Probability %"] = (df["Probability"] * 100).round(2)
                    
                    st.markdown('<div class="analysis-section">', unsafe_allow_html=True)
                    colc1, colc2 = st.columns([1.2, 1])
                    with colc1:
                        st.bar_chart(df.set_index("Disease")["Probability"]) 
                    with colc2:
                        st.dataframe(df.set_index("Disease"))
                    st.markdown('</div>', unsafe_allow_html=True)

                    if result['predicted_class'] in DISEASE_INFO:
                        info = DISEASE_INFO[result['predicted_class']]
                        st.markdown(f"""
                        <div class="disease-info">
                            <h4>ℹ️ About {result['predicted_class']}</h4>
                            <p><strong>Description:</strong> {info['description']}</p>
                            <p><strong>Symptoms:</strong> {info['symptoms']}</p>
                            <p><strong>Treatment:</strong> {info['treatment']}</p>
                        </div>
                        """, unsafe_allow_html=True)

                    buf = io.BytesIO()
                    image.save(buf, format="PNG")
                    img_bytes = buf.getvalue()
                    st.session_state.history.insert(0, {
                        "image": img_bytes,
                        "predicted_class": result['predicted_class'],
                        "confidence": result['confidence']
                    })
                    st.session_state.history = st.session_state.history[:10]

                except Exception as e:
                    st.error(f"Error during prediction: {e}")
    else:
        st.info("👆 Upload an image or click '📷 Open Camera' to capture one")


def about_page():
    st.header("ℹ️ About This Application")
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["Overview", "How it works", "Model Details", "Dataset & Training", "Disclaimer"])
    
    with tab1:
        st.markdown("""
        ## 🔬 Skin Disease Classification System
        
        This advanced AI-powered application provides automated classification for **13 different types of skin lesions** 
        using state-of-the-art deep learning techniques. Built for educational and research purposes, it offers 
        instant analysis of skin images with detailed probability distributions and confidence scores.
        
        ### 🎯 Key Features
        - **Real-time Analysis**: Upload or capture images for instant classification
        - **High Accuracy**: Trained on a comprehensive dataset of skin lesion images
        - **Detailed Insights**: View top-5 predictions with confidence scores
        - **Educational Content**: Learn about different skin conditions and treatments
        - **User-Friendly**: Intuitive interface with camera support and history tracking
        
        ### 📊 Supported Conditions
        The model can identify 13 different skin lesion types including benign moles, various forms of skin cancer, 
        and other dermatological conditions commonly encountered in clinical practice.
        """)
        st.info("⚠️ **Important**: This is not a medical device. Always consult a qualified dermatologist for professional diagnosis and treatment.")
    
    with tab2:
        st.markdown("""
        ## 🔄 How the System Works
        
        ### Step 1: Image Input
        - **Upload**: Select an image file from your device (JPG, PNG, BMP supported)
        - **Capture**: Use your device's camera for real-time image capture
        - **Quality**: For best results, ensure good lighting and clear focus on the lesion
        
        ### Step 2: Preprocessing
        - Image is automatically resized to 150x150 pixels (optimal for the model)
        - Normalization applied using ImageNet standards
        - Color space conversion to RGB format
        
        ### Step 3: AI Analysis
        - Deep convolutional neural network processes the image
        - Feature extraction through multiple convolutional layers
        - Classification through fully connected layers with dropout regularization
        
        ### Step 4: Results Display
        - **Primary Prediction**: Most likely skin condition with confidence score
        - **Probability Distribution**: Top-5 predictions with percentage breakdown
        - **Educational Information**: Description, symptoms, and treatment options
        - **History Tracking**: Recent analyses saved for reference
        """)
    
    with tab3:
        st.markdown("""
        ## 🧠 Model Architecture & Technical Details
        
        ### Neural Network Structure
        The model uses a custom **Convolutional Neural Network (CNN)** architecture specifically designed for skin lesion classification:
        
        **Feature Extraction Layers:**
        - 3 Convolutional blocks with increasing filters (64 → 128 → 256)
        - ReLU activation functions for non-linearity
        - MaxPooling layers for dimensionality reduction
        - Kernel size: 3x3 with 'same' padding for feature preservation
        
        **Classification Head:**
        - Flatten layer to convert 2D features to 1D
        - 4 Fully connected layers (512 → 256 → 128 → 64 → 13)
        - Batch Normalization for stable training
        - Dropout (0.1) for regularization and overfitting prevention
        - Final layer outputs 13 classes (one for each skin condition)
        
        ### Training Specifications
        - **Framework**: PyTorch with CUDA acceleration
        - **Optimizer**: Adam with learning rate 0.0001 and weight decay 1e-5
        - **Loss Function**: Cross-Entropy Loss for multi-class classification
        - **Data Augmentation**: Random horizontal/vertical flips, rotation, color jitter
        - **Early Stopping**: Prevents overfitting with patience of 10 epochs
        - **Learning Rate Scheduling**: Reduces LR by 50% when validation loss plateaus
        
        ### Performance Metrics
        - Model trained for up to 70 epochs with early stopping
        - Validation accuracy and loss monitored throughout training
        - Best model weights saved based on validation performance
        """)
    
    with tab4:
        st.markdown("""
        ## 📚 Dataset & Training Process
        
        ### Dataset Information
        - **Source**: Kaggle Machine Learning Wing Axios Cup 2 Competition
        - **Total Classes**: 13 different skin lesion types
        - **Image Resolution**: Resized to 150x150 pixels for consistency
        - **Data Split**: 80% training, 20% validation using stratified sampling
        - **Augmentation**: Applied to training data to increase diversity
        
        ### Class Distribution
        The dataset includes various skin conditions with different prevalence rates:
        - **Benign Conditions**: Melanocytic Nevus, Seborrheic Keratosis, Dermatofibroma
        - **Malignant Conditions**: Melanoma, Basal Cell Carcinoma, Squamous Cell Carcinoma
        - **Other Lesions**: Blue Naevus, Vascular Lesions, Actinic Keratosis, and more
        
        ### Training Methodology
        1. **Data Preprocessing**: Images normalized and augmented for robustness
        2. **Model Training**: CNN trained with backpropagation and gradient descent
        3. **Validation**: Performance monitored on held-out validation set
        4. **Early Stopping**: Training stopped when validation performance plateaus
        5. **Model Selection**: Best performing model saved for deployment
        
        ### Technical Implementation
        - **Batch Size**: 32 images per batch for efficient training
        - **Device**: GPU acceleration when available, CPU fallback
        - **Memory Management**: Optimized for both training and inference
        - **Reproducibility**: Fixed random seeds for consistent results
        """)
    
    with tab5:
        st.markdown("""
        ## ⚠️ Important Disclaimers & Limitations
        
        ### Medical Disclaimer
        **This application is for educational and research purposes only.**
        
        - ❌ **NOT a medical device** - Cannot replace professional medical diagnosis
        - ❌ **NOT FDA approved** - Not intended for clinical decision-making
        - ❌ **NOT a substitute** for dermatologist consultation
        - ✅ **Educational tool** - For learning about skin conditions
        - ✅ **Research aid** - For academic and research purposes
        
        ### Limitations
        - **Accuracy**: Model performance may vary with image quality and lighting
        - **Bias**: Training data may not represent all skin types and conditions
        - **Updates**: Model may not reflect latest medical knowledge
        - **Context**: Cannot consider patient history or other clinical factors
        
        ### When to Seek Medical Help
        Always consult a qualified dermatologist if you notice:
        - Changes in existing moles or lesions
        - New or unusual skin growths
        - Lesions that bleed, itch, or change rapidly
        - Any concerns about skin health
        
        ### Data Privacy
        - Images are processed locally on your device
        - No data is transmitted to external servers
        - Analysis history is stored locally in your browser
        - You maintain full control over your medical images
        """)
        st.error("🚨 **URGENT**: If you have concerns about skin cancer or any serious skin condition, please consult a healthcare professional immediately.")


def disease_info_page():
    st.header("📚 Disease Information")
    selected = st.selectbox("Select a disease to learn more:", SKIN_DISEASES, key="disease_select")
    if selected in DISEASE_INFO:
        info = DISEASE_INFO[selected]
        st.markdown(f"""
        <div class="disease-info">
            <h3>🔍 {selected}</h3>
            <p><strong>Description:</strong> {info['description']}</p>
            <p><strong>Symptoms:</strong> {info['symptoms']}</p>
            <p><strong>Treatment:</strong> {info['treatment']}</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="disease-info">
            <h3>🔍 {selected}</h3>
            <p class="muted">Detailed information is not available for this condition yet.</p>
            <p>Please consult reputable medical sources or a dermatologist for guidance.</p>
        </div>
        """, unsafe_allow_html=True)


def main():
    st.markdown('<div class="main-header">🔬 Skin Disease Prediction System</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Upload or capture an image for AI-based prediction</div>', unsafe_allow_html=True)

    ensure_session_state()

    try:
        model, device = load_trained_model()
    except Exception as e:
        st.error(f"Model failed to load: {e}")
        st.stop()
    if model is None:
        st.stop()

    st.sidebar.title("📋 Navigation")
    page = st.sidebar.selectbox("Choose a page", ["Prediction", "About", "Disease Information"], key="page")

    if page == "Prediction":
        prediction_page(model, device)
    elif page == "About":
        about_page()
    elif page == "Disease Information":
        disease_info_page()


if __name__ == "__main__":
    main()

