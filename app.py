import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO
from tensorflow.keras.models import load_model # type: ignore
import tempfile
import os
import torch

# Function to load YOLO model with caching
@st.cache_resource
def load_yolo_model(model_path):
    path = f"object_detection_model/best_{model_path}.pt"
    if not os.path.exists(path):
        st.error(f"YOLO model not found: {path}")
        return None
    model = YOLO(path)
    # Try to use CUDA if available, otherwise use CPU
    if torch.cuda.is_available():
        model.to('cuda')
    else:
        model.to('cpu')
    return model

# Function to load CNN model with caching
@st.cache_resource
def load_cnn_model(model_path):
    path = f"classification_model/{model_path}_classify_25_cnn.h5"
    if not os.path.exists(path):
        st.error(f"CNN model not found: {path}")
        return None
    model = load_model(path)
    return model

# Streamlit app
st.title("Object Detection and Classification")

# Dropdown menu for selecting YOLO or classification model
yolonclassification_model_option = st.selectbox(
    "Select YOLO Model",
    ("capsule", "candle", "cashew", "fryums")
)


# Load the selected YOLO and CNN models
yolo_model = load_yolo_model(yolonclassification_model_option)
cnn_model = load_cnn_model(yolonclassification_model_option)

# Check if models loaded successfully
if yolo_model is None or cnn_model is None:
    st.error("Failed to load models. Please check the model files exist.")
    st.stop()

# Upload video file
uploaded_file = st.file_uploader("Upload a video file", type=["mp4", "avi", "mov"])

if uploaded_file is not None:
    # Save uploaded video to a temporary file
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
    tfile.write(uploaded_file.read())
    tfile.close()
    
    # Load the video file
    video_path = tfile.name
    video = cv2.VideoCapture(video_path)

    # Get video properties
    frame_width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH) // 2)
    frame_height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT) // 2)
    fps = int(video.get(cv2.CAP_PROP_FPS))

    # Initialize VideoWriter to save the output video
    output_video_path = './output_video.mp4'
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (frame_width, frame_height))

    frame_skip = 2  # Process every 2nd frame
    frame_count = 0

    # Process video frames
    while video.isOpened():
        ret, frame = video.read()
        frame_count += 1
        
        # Break the loop if any video frame is not read properly
        if not ret:
            break
        
        # Skip frames to increase processing speed
        if frame_count % frame_skip != 0:
            continue
        
        # Reduce input resolution for faster processing
        frame = cv2.resize(frame, (frame_width, frame_height))
        
        # Detect objects in the frame using YOLO model
        results = yolo_model(frame)
        
        # Iterate through detected objects and classify them
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                
                # Validate bounding box coordinates
                if x2 <= x1 or y2 <= y1:
                    continue
                
                # Ensure coordinates are within frame bounds
                x1 = max(0, min(x1, frame_width))
                y1 = max(0, min(y1, frame_height))
                x2 = max(0, min(x2, frame_width))
                y2 = max(0, min(y2, frame_height))
                
                # Crop the detected object from the frame
                cropped_frame = frame[y1:y2, x1:x2]
                
                # Skip if cropped frame is empty or too small
                if cropped_frame.size == 0 or cropped_frame.shape[0] < 10 or cropped_frame.shape[1] < 10:
                    continue
                
                try:
                    # Preprocess the cropped frame for CNN model
                    # Model was trained with 64x64 input size (as per classification_model_training.ipynb)
                    cropped_frame_resized = cv2.resize(cropped_frame, (64, 64))
                    
                    # Ensure the image has 3 channels (RGB)
                    if len(cropped_frame_resized.shape) == 2:
                        cropped_frame_resized = cv2.cvtColor(cropped_frame_resized, cv2.COLOR_GRAY2BGR)
                    elif cropped_frame_resized.shape[2] == 4:
                        cropped_frame_resized = cv2.cvtColor(cropped_frame_resized, cv2.COLOR_BGRA2BGR)
                    
                    cropped_frame_resized = cropped_frame_resized.astype('float32') / 255.0
                    cropped_frame_resized = np.expand_dims(cropped_frame_resized, axis=0)
                    
                    # Verify input shape is (1, 64, 64, 3)
                    if cropped_frame_resized.shape != (1, 64, 64, 3):
                        continue
                    
                    # Classify the cropped frame using CNN model
                    prediction = cnn_model.predict(cropped_frame_resized, verbose=0)
                    # Model uses binary classification (sigmoid output): 0 = defective, 1 = good
                    # Handle different output shapes
                    if prediction.ndim > 1:
                        probability = prediction[0][0] if prediction.shape[1] == 1 else prediction[0][np.argmax(prediction[0])]
                    else:
                        probability = prediction[0]
                    class_label = 0 if probability < 0.5 else 1
                    
                    # Determine the color of the bounding box
                    if class_label == 0:  # Defective
                        contour_color = (0, 0, 255)  # Red for defective
                    else:  # Good/Non-defective
                        contour_color = (0, 255, 0)  # Green for non-defective
                except Exception as e:
                    # If classification fails, use default color (yellow for unknown)
                    contour_color = (0, 255, 255)  # Yellow for error/unknown
                
                # Draw the bounding box on the frame
                cv2.rectangle(frame, (x1, y1), (x2, y2), contour_color, 2)
        
        # Write the frame with bounding boxes to the output video
        out.write(frame)
        
        # Display the frame with bounding boxes (optional)
        st.image(frame, channels="BGR")

    # Release the video capture and writer objects and close all OpenCV windows
    video.release()
    out.release()
    cv2.destroyAllWindows()
    
    # Clean up temporary file
    try:
        os.unlink(video_path)
    except:
        pass

    # Display the processed video
    st.video(output_video_path)