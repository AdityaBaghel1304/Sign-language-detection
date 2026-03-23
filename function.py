# import dependency
import cv2
import numpy as np
import os
import mediapipe as mp

mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
mp_hands = mp.solutions.hands


def mediapipe_detection(image, model):
    """Convert BGR image to RGB, detect hands, convert back to BGR."""
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image.flags.writeable = False
    results = model.process(image)
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return image, results


def draw_styled_landmarks(image, results):
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                image,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style()
            )


def extract_keypoints(results):
    """
    Returns 63 keypoints as a NumPy array.
    If NO hand is detected → returns zero array of shape (63,)
    This prevents model input errors.
    """
    if results.multi_hand_landmarks:
        # Use only first detected hand
        hand_landmarks = results.multi_hand_landmarks[0]
        return np.array([[res.x, res.y, res.z] for res in hand_landmarks.landmark]).flatten()

    # Return zero vector when no hands detected
    return np.zeros(21 * 3)


# Path for exported data
DATA_PATH = os.path.join('MP_Data')

# List of all signs
actions = np.array(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))

# Data collection settings
no_sequences = 30
sequence_length = 30
