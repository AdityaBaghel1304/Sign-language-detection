from flask import Flask, render_template, Response
import cv2
import numpy as np
from keras.models import load_model
import mediapipe as mp

app = Flask(__name__)

# Load Model
model = load_model("sign_model.h5")
actions = np.array(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
  # Your classes

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1,
                        min_detection_confidence=0.5,
                        min_tracking_confidence=0.5)

def generate_frames():
    cap = cv2.VideoCapture(0)

    sequence = []

    while True:
        success, frame = cap.read()
        if not success:
            break
        
        # Crop ROI
        roi = frame[40:400, 0:300]

        # Mediapipe detection
        imageRGB = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
        results = hands.process(imageRGB)

        # Extract keypoints
        keypoints = []
        if results.multi_hand_landmarks:
            for lm in results.multi_hand_landmarks:
                for point in lm.landmark:
                    keypoints.append(point.x)
                    keypoints.append(point.y)
                    keypoints.append(point.z)
        
        if len(keypoints) == 63:
            sequence.append(keypoints)
            sequence = sequence[-30:]

            if len(sequence) == 30:
                res = model.predict(np.expand_dims(sequence, axis=0))[0]
                predicted = actions[np.argmax(res)]
                cv2.putText(frame, f"Prediction: {predicted}", (20, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

        # Encode frame
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_final = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_final + b'\r\n')

@app.route('/')
def index():
    return render_template("index.html")

@app.route('/video')
def video():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    app.run(debug=True)
