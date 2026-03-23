import os
import cv2

# Base directory for saving images
directory = "Image/"

# Create subdirectories (A–Z) if they don’t exist
for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
    os.makedirs(os.path.join(directory, letter), exist_ok=True)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Count images already present in each folder
    count = {ch: len(os.listdir(os.path.join(directory, ch))) for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"}

    # Draw region of interest (ROI) on frame
    cv2.rectangle(frame, (0, 40), (300, 400), (255, 255, 255), 2)

    cv2.imshow("data", frame)
    roi = frame[40:400, 0:300]
    cv2.imshow("ROI", roi)

    # Capture key press
    key = cv2.waitKey(10) & 0xFF

    # Save ROI when user presses a-z
    if ord('a') <= key <= ord('z'):
        letter = chr(key).upper()   # Convert pressed key to uppercase folder name
        filename = os.path.join(directory, letter, f"{count[letter]}.png")
        cv2.imwrite(filename, roi)
        print(f"Saved: {filename}")

    # Press 'q' to quit
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
