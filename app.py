import os
import tempfile
import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

# -----------------------------------------------------------------------------
# Configuration and Initialization
# -----------------------------------------------------------------------------
st.set_page_config(page_title="PriorityLane Preemption", layout="wide")

MODEL_PATH = 'priority_lane_model.keras'
CLASSES = ['ambulance', 'fire_truck', 'news_van', 'police_car']
TRIGGER_CLASSES = ['ambulance', 'fire_truck', 'police_car']
CONFIDENCE_THRESHOLD = 0.75  # 75%

@st.cache_resource
def load_priority_model():
    """Loads the robust Keras model without compiling to avoid custom object errors."""
    try:
        model = tf.keras.models.load_model(MODEL_PATH, compile=False)
        return model
    except Exception as e:
        st.error(f"Error loading model from {MODEL_PATH}: {e}")
        return None

model = load_priority_model()

# -----------------------------------------------------------------------------
# Core Prediction Logic
# -----------------------------------------------------------------------------
def predict_frame(frame, model):
    """
    Prepares a CV2 frame (BGR) for the model and returns the prediction label and confidence.
    """
    resized = cv2.resize(frame, (224, 224))
    rgb_frame = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    
    # Expand dims to batch size 1 and cast to float32
    # NOTE: We do not call mobilenet_v2.preprocess_input here.
    # The training architecture already embedded `preprocess_input` directly into the Keras layer stack.
    input_arr = np.expand_dims(rgb_frame, axis=0).astype(np.float32)
    
    preds = model.predict(input_arr, verbose=0)
    
    class_idx = np.argmax(preds[0])
    confidence = preds[0][class_idx]
    label = CLASSES[class_idx]
    
    return label, confidence

def render_preemption_logic(label, confidence, placeholder_ui):
    """
    Evaluates the prediction and updates the Streamlit status placeholder with an HTML Traffic Light.
    """
    is_preemption = (confidence >= CONFIDENCE_THRESHOLD and label in TRIGGER_CLASSES)
    
    red_opacity = "0.2" if is_preemption else "1.0"
    green_opacity = "1.0" if is_preemption else "0.2"
    
    status_text = "STATUS: PREEMPTION ACTIVE" if is_preemption else "STATUS: NORMAL OPERATION"
    status_color = "#34c759" if is_preemption else "#ff3b30"
    
    if is_preemption:
        detail_msg = f"Detected: {label.replace('_', ' ').upper()} ({confidence:.1%})"
    else:
        if confidence < CONFIDENCE_THRESHOLD:
            detail_msg = f"Low confidence: {confidence:.1%}"
        else:
            detail_msg = f"Ignored class: {label.replace('_', ' ').upper()}"
            
    html_code = f"""
    <div style="display: flex; flex-direction: column; align-items: center; justify-content: center; padding: 25px; background-color: #2b2b2b; border-radius: 10px; border: 1px solid #444;">
        <div style="background-color: #1a1a1a; padding: 20px; border-radius: 20px; width: 90px; display: flex; flex-direction: column; align-items: center; gap: 20px; margin-bottom: 25px; border: 2px solid #333;">
            <!-- Red Light -->
            <div style="width: 50px; height: 50px; border-radius: 50%; background-color: #ff3b30; opacity: {red_opacity}; box-shadow: 0 0 { '20px #ff3b30' if not is_preemption else '0px' };"></div>
            <!-- Green Light -->
            <div style="width: 50px; height: 50px; border-radius: 50%; background-color: #34c759; opacity: {green_opacity}; box-shadow: 0 0 { '20px #34c759' if is_preemption else '0px' };"></div>
        </div>
        <h3 style="color: {status_color}; margin: 0; text-align: center; font-family: sans-serif; letter-spacing: 1px;">{status_text}</h3>
        <p style="color: #aaaaaa; margin-top: 15px; text-align: center; font-family: monospace; font-size: 14px;">{detail_msg}</p>
    </div>
    """
    
    placeholder_ui.markdown(html_code, unsafe_allow_html=True)

def render_waiting_state(placeholder_ui):
    """Renders the default waiting state traffic light."""
    html_code = f"""
    <div style="display: flex; flex-direction: column; align-items: center; justify-content: center; padding: 25px; background-color: #2b2b2b; border-radius: 10px; border: 1px solid #444;">
        <div style="background-color: #1a1a1a; padding: 20px; border-radius: 20px; width: 90px; display: flex; flex-direction: column; align-items: center; gap: 20px; margin-bottom: 25px; border: 2px solid #333;">
            <div style="width: 50px; height: 50px; border-radius: 50%; background-color: #ff3b30; opacity: 1.0; box-shadow: 0 0 20px #ff3b30;"></div>
            <div style="width: 50px; height: 50px; border-radius: 50%; background-color: #34c759; opacity: 0.2;"></div>
        </div>
        <h3 style="color: #ff3b30; margin: 0; text-align: center; font-family: sans-serif; letter-spacing: 1px;">STATUS: NORMAL OPERATION</h3>
        <p style="color: #aaaaaa; margin-top: 15px; text-align: center; font-family: monospace; font-size: 14px;">Waiting for Feed...</p>
    </div>
    """
    placeholder_ui.markdown(html_code, unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Streamlit GUI Layout
# -----------------------------------------------------------------------------
st.title("PriorityLane: Live Action Preemption System")
st.markdown("An emergency vehicle classification engine simulating traffic light preemption.")

st.sidebar.header("Input Source Selection")
input_source = st.sidebar.radio("Choose Input:", ("Upload Image", "Upload Video", "Live Webcam"))

# Setup 2-column layout (65% width for video/image, 35% width for statuses)
col1, col2 = st.columns([0.65, 0.35])

with col1:
    frame_placeholder = st.empty()
    if input_source != "Live Webcam":
        frame_placeholder.info("Select or upload an input source from the sidebar.")
        
with col2:
    status_ui = st.empty()
    render_waiting_state(status_ui)

if input_source == "Upload Image":
    uploaded_file = st.sidebar.file_uploader("Upload a traffic image...", type=['jpg', 'jpeg', 'png'])
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        frame = np.array(image)
        
        # Ensure image is BGR for OpenCV generic pipeline
        if len(frame.shape) == 3 and frame.shape[2] == 3:
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        elif len(frame.shape) == 3 and frame.shape[2] == 4:
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)
        else:
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

        if model:
            label, confidence = predict_frame(frame_bgr, model)
            render_preemption_logic(label, confidence, status_ui)
            
            # Predict & Annotate text onto frame
            text = f"{label.upper()} ({confidence:.1%})"
            color = (0, 0, 255) if label in TRIGGER_CLASSES and confidence >= CONFIDENCE_THRESHOLD else (0, 255, 0)
            cv2.putText(frame_bgr, text, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 3, cv2.LINE_AA)
            
            # Render back to RGB inside Streamlit display inside col1
            frame_placeholder.image(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)

elif input_source == "Upload Video":
    uploaded_video = st.sidebar.file_uploader("Upload a traffic video...", type=['mp4', 'mov', 'avi'])
    
    if uploaded_video is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
        tfile.write(uploaded_video.read())
        temp_file_path = tfile.name
        tfile.close()
        
        cap = cv2.VideoCapture(temp_file_path)
        
        try:
            if not cap.isOpened():
                st.error("Error: Could not open the uploaded video.")
            else:
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        # End of video reached
                        break
                    
                    if model:
                        label, confidence = predict_frame(frame, model)
                        render_preemption_logic(label, confidence, status_ui)
                        
                        # Pre-annotate OpenCV text directly onto the video feed matrix
                        text = f"{label.upper()} ({confidence:.1%})"
                        color = (0, 0, 255) if label in TRIGGER_CLASSES and confidence >= CONFIDENCE_THRESHOLD else (0, 255, 0)
                        cv2.putText(frame, text, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3, cv2.LINE_AA)
                        
                        # Print into stream (Streamlit expects RGB array natively)
                        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        frame_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)
        finally:
            cap.release()
            try:
                os.remove(temp_file_path)
            except Exception as e:
                pass # Fail silently for cleanup errors on stream end

elif input_source == "Live Webcam":
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Webcam Controls")
    
    sidebar_col1, sidebar_col2 = st.sidebar.columns(2)
    start_btn = sidebar_col1.button("Start Webcam")
    stop_btn = sidebar_col2.button("Stop Webcam")
    
    # Session state protects state variables between button clicks
    if 'run_webcam' not in st.session_state:
        st.session_state.run_webcam = False
        
    if start_btn:
        st.session_state.run_webcam = True
    if stop_btn:
        st.session_state.run_webcam = False

    if st.session_state.run_webcam:
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            st.error("Error: Could not open webcam source 0.")
        else:
            # Continually poll the stream loop as long as `run_webcam` validates to True
            while cap.isOpened() and st.session_state.run_webcam:
                ret, frame = cap.read()
                if not ret:
                    st.error("Error: Failed to fetch valid read from webcam.")
                    break
                
                if model:
                    label, confidence = predict_frame(frame, model)
                    render_preemption_logic(label, confidence, status_ui)
                    
                    # Pre-annotate OpenCV text directly onto the video feed matrix
                    text = f"{label.upper()} ({confidence:.1%})"
                    color = (0, 0, 255) if label in TRIGGER_CLASSES and confidence >= CONFIDENCE_THRESHOLD else (0, 255, 0)
                    cv2.putText(frame, text, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3, cv2.LINE_AA)
                    
                    # Print into stream (Streamlit expects RGB array natively)
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frame_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)
                    
            cap.release()
            cv2.destroyAllWindows()
            # Clear UI to wait state when stopped
            render_waiting_state(status_ui)
            frame_placeholder.empty()
    else:
        frame_placeholder.info("Click 'Start Webcam' in the sidebar to stream inference.")
