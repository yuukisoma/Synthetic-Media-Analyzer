import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load model
model = load_model("deepfake_detector.keras")

# Load face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

st.title("🎭 Deepfake Detection System")
st.write("Upload a video to check if it is REAL or FAKE")

uploaded_file = st.file_uploader("Choose a video", type=["mp4", "avi", "mov"])

if uploaded_file is not None:
    st.video(uploaded_file)

    # Save temporarily
    with open("temp_video.mp4", "wb") as f:
        f.write(uploaded_file.read())

    cap = cv2.VideoCapture("temp_video.mp4")

    faces = []

    while len(faces) < 5:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        detected_faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        if len(detected_faces) > 0:
            x, y, w, h = detected_faces[0]
            face = frame[y:y+h, x:x+w]

            face = cv2.resize(face, (224, 224))
            face = face / 255.0
            faces.append(face)

    cap.release()

    if len(faces) == 0:
        st.error("No face detected")
    else:
        faces = np.array(faces)
        preds = model.predict(faces)
        avg_pred = np.mean(preds, axis=0)

        real_percent = avg_pred[0] * 100
        fake_percent = avg_pred[1] * 100

        st.subheader("Result")

        if fake_percent > real_percent:
            st.error(f"⚠️ FAKE VIDEO ({fake_percent:.2f}%)")
        else:
            st.success(f"✅ REAL VIDEO ({real_percent:.2f}%)")

        # 🔥 Fancy progress bars
        st.write("### Confidence Levels")
        st.progress(int(real_percent))
        st.write(f"REAL: {real_percent:.2f}%")

        st.progress(int(fake_percent))
        st.write(f"FAKE: {fake_percent:.2f}%")