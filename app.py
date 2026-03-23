import cv2
import numpy as np
import mediapipe as mp
from function import *   # mediapipe_detection, extract_keypoints, actions
from tensorflow.keras.models import load_model

# Load model - adjust filename to your model if different
model = load_model("sign_model.h5")

# colors and params
colors = [(245, 117, 16)] * len(actions)
THRESHOLD = 0.5      # original threshold
VOTE_WINDOW = 5      # original voting window

# containers
sequence = []
sentence = []
accuracy = []
predictions = []

mp_hands = mp.solutions.hands
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Cannot open camera")

with mp_hands.Hands(model_complexity=0,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5) as hands:

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # create display copy and ROI
        frame_display = frame.copy()
        roi = frame[40:400, 0:300]   # detection area

        # draw ROI rectangle
        cv2.rectangle(frame_display, (0,40), (300,400), (255,255,255), 2)

        # mediapipe detection on roi
        image, results = mediapipe_detection(roi, hands)
        keypoints = extract_keypoints(results)

        # ensure keypoints always present (function.py patch already does this)
        if keypoints is None:
            keypoints = np.zeros(21*3)

        sequence.append(keypoints)
        sequence = sequence[-30:]

        # default values for debug overlay
        raw_label = "---"
        raw_conf = 0.0
        stable_label = "---"
        stable_conf = 0.0

        # prediction logic (with debug)
        try:
            if len(sequence) == 30:
                res = model.predict(np.expand_dims(sequence, axis=0))[0]   # vector
                pred_index = int(np.argmax(res))
                raw_label = actions[pred_index]
                raw_conf = float(res[pred_index])

                # append index to predictions history for voting
                predictions.append(pred_index)
                predictions = predictions[-50:]  # keep length reasonable

                # STABLE decision (voting + threshold)
                if len(predictions) >= VOTE_WINDOW and all(p == pred_index for p in predictions[-VOTE_WINDOW:]):
                    if raw_conf > THRESHOLD:
                        if len(sentence) == 0 or actions[pred_index] != sentence[-1]:
                            sentence.append(actions[pred_index])
                            accuracy.append(f"{raw_conf*100:.2f}%")
                            # keep only last
                            sentence = sentence[-1:]
                            accuracy = accuracy[-1:]
                # prepare stable display
                if len(sentence) > 0:
                    stable_label = sentence[-1]
                    stable_conf = float(accuracy[-1].replace("%",""))/100.0

        except Exception as e:
            # safe debug print
            print("Prediction exception:", e)

        # ---------- DRAW DEBUG TEXT ON FRAME ----------
        # top bar background
        cv2.rectangle(frame_display, (0,0), (500,60), (100,149,237), -1)

        # RAW prediction always visible for debugging
        raw_text = f"RAW: {raw_label} ({raw_conf*100:.1f}%)"
        cv2.putText(frame_display, raw_text, (10,25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2, cv2.LINE_AA)

        # STABLE (accepted) prediction
        stable_text = f"STABLE: {stable_label} ({stable_conf*100:.1f}%)"
        cv2.putText(frame_display, stable_text, (10,50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2, cv2.LINE_AA)

        # show both windows
        cv2.imshow("Sign Language Detection", frame_display)
        cv2.imshow("ROI", roi)

        # press q to quit
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
