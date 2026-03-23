"""
gui_collect_enhanced_fixed.py

Fixed version: ensures Tk root is created before any Tkinter Variable objects.
"""

import os
import cv2
import time
import threading
import numpy as np
from tkinter import *
from tkinter import ttk, messagebox
from PIL import Image, ImageTk

# --- CONFIG ---
BASE_IMAGE_DIR = "Image"
BASE_SEQ_DIR = "MP_Data"
ROI_TOPLEFT = (0, 40)       # x,y
ROI_BOTTOMRIGHT = (300, 400) # x,y
SEQ_LENGTH = 30             # frames per sequence
WEBCAM_INDEX = 0

# Create needed folders (file-system side; safe to do before GUI)
os.makedirs(BASE_IMAGE_DIR, exist_ok=True)
for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
    os.makedirs(os.path.join(BASE_IMAGE_DIR, ch), exist_ok=True)
os.makedirs(BASE_SEQ_DIR, exist_ok=True)

# --- Build root early (must exist before BooleanVar / IntVar) ---
root = Tk()
root.title("Sign Language Data Collector (Enhanced)")
root.geometry("900x900")

# --- Globals that depend on Tk root ---
sequence_mode = BooleanVar(value=False)
sequence_length_var = IntVar(value=SEQ_LENGTH)
counts_var = StringVar()

# --- Other globals ---
cap = None
running = False
current_frame = None
counts = {}
for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
    folder = os.path.join(BASE_IMAGE_DIR, ch)
    counts[ch] = len([f for f in os.listdir(folder) if f.lower().endswith(('.png','.jpg','.jpeg'))])

# --- Helper functions ---
def start_camera():
    global cap, running
    if running:
        return
    cap = cv2.VideoCapture(WEBCAM_INDEX)
    if not cap.isOpened():
        messagebox.showerror("Camera Error", "Unable to open webcam. Check camera index/permission.")
        return
    running = True
    status_label.config(text="Camera started")
    update_frame()

def stop_camera():
    global cap, running
    if not running:
        return
    running = False
    status_label.config(text="Camera stopped")
    if cap is not None:
        cap.release()

def close_app():
    global cap, running
    running = False
    if cap is not None and cap.isOpened():
        cap.release()
    root.quit()
    root.destroy()

def get_next_filename(letter):
    folder = os.path.join(BASE_IMAGE_DIR, letter)
    count = len([f for f in os.listdir(folder) if f.lower().endswith(('.png','.jpg'))])
    return os.path.join(folder, f"{count}.png")

def save_roi_image(letter):
    global current_frame
    if current_frame is None:
        status_label.config(text="No frame available to save")
        return None
    x1, y1 = ROI_TOPLEFT
    x2, y2 = ROI_BOTTOMRIGHT
    h, w = current_frame.shape[:2]
    x2c = min(x2, w)
    y2c = min(y2, h)
    roi = current_frame[y1:y2c, x1:x2c]
    folder = os.path.join(BASE_IMAGE_DIR, letter)
    os.makedirs(folder, exist_ok=True)
    filename = get_next_filename(letter)
    cv2.imwrite(filename, roi)
    counts[letter] = counts.get(letter, 0) + 1
    status_label.config(text=f"Saved: {filename}")
    update_counts_display()
    return filename

def record_sequence(letter, seq_len):
    global cap, running
    if not running or cap is None or not cap.isOpened():
        status_label.config(text="Camera not running. Start camera first.")
        return

    letter_dir = os.path.join(BASE_SEQ_DIR, letter)
    os.makedirs(letter_dir, exist_ok=True)
    existing = [d for d in os.listdir(letter_dir) if os.path.isdir(os.path.join(letter_dir, d)) and d.isdigit()]
    next_idx = max([int(d) for d in existing], default=-1) + 1
    target_dir = os.path.join(letter_dir, str(next_idx))
    os.makedirs(target_dir, exist_ok=True)

    saved = 0
    status_label.config(text=f"Recording sequence {next_idx} for {letter}...")
    for i in range(seq_len):
        ret, frame = cap.read()
        if not ret:
            status_label.config(text="Frame read failed during sequence capture.")
            break
        x1, y1 = ROI_TOPLEFT
        x2, y2 = ROI_BOTTOMRIGHT
        h, w = frame.shape[:2]
        x2c = min(x2, w)
        y2c = min(y2, h)
        roi = frame[y1:y2c, x1:x2c]
        img_path = os.path.join(target_dir, f"{i}.png")
        cv2.imwrite(img_path, roi)
        saved += 1
        cv2.waitKey(50)
    status_label.config(text=f"Saved {saved}/{seq_len} frames to {target_dir}")
    counts[letter] = counts.get(letter, 0) + 1
    update_counts_display()

def capture_action(letter):
    if sequence_mode.get():
        seq_len = sequence_length_var.get()
        threading.Thread(target=record_sequence, args=(letter, seq_len), daemon=True).start()
    else:
        save_roi_image(letter)

def update_counts_display():
    parts = [f"{ch}:{counts.get(ch,0)}" for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]
    counts_text = "  ".join(parts)
    counts_var.set(counts_text)

def on_keypress(event):
    key = event.keysym.lower()
    if key == 's':
        start_camera()
    elif key == 't':
        stop_camera()
    elif key == 'q':
        close_app()
    elif len(key) == 1 and 'a' <= key <= 'z':
        capture_action(key.upper())

def update_frame():
    global current_frame, cap
    if not running or cap is None:
        return
    ret, frame = cap.read()
    if not ret:
        status_label.config(text="Failed to read frame from camera")
        return
    current_frame = frame.copy()
    x1, y1 = ROI_TOPLEFT
    x2, y2 = ROI_BOTTOMRIGHT
    cv2.rectangle(current_frame, (x1, y1), (x2, y2), (255, 255, 255), 2)
    cv2.putText(current_frame, "Put hand inside box", (x1+5, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)
    rgb = cv2.cvtColor(current_frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb)
    imgtk = ImageTk.PhotoImage(image=img.resize((640, 480)))
    video_label.imgtk = imgtk
    video_label.configure(image=imgtk)
    video_label.after(15, update_frame)

# --- Build GUI (widgets) ---
# Top frame for video
top_frame = Frame(root)
top_frame.pack(padx=10, pady=6)

video_label = Label(top_frame)
video_label.pack()

# Status & controls
control_frame = Frame(root)
control_frame.pack(fill=X, padx=8, pady=6)

status_label = Label(control_frame, text="Press S to start camera", anchor=W, font=("Times New Roman", 11))
status_label.pack(side=LEFT, padx=6)

counts_summary = Label(control_frame, textvariable=counts_var, font=("Times New Roman", 9), anchor=W, justify=LEFT)
counts_summary.pack(side=LEFT, padx=10)
update_counts_display()

# Sequence mode controls
seq_frame = Frame(root)
seq_frame.pack(fill=X, padx=6, pady=2)
seq_chk = Checkbutton(seq_frame, text="Sequence mode (save N frames)", variable=sequence_mode)
seq_chk.pack(side=LEFT)
seq_len_entry = Spinbox(seq_frame, from_=5, to=120, textvariable=sequence_length_var, width=5)
seq_len_entry.pack(side=LEFT, padx=6)
seq_note = Label(seq_frame, text="(saves to MP_Data/<LETTER>/<index>/* )", font=("Times New Roman", 9))
seq_note.pack(side=LEFT, padx=6)

# Buttons panel (alphabet)
buttons_outer = Frame(root)
buttons_outer.pack(padx=8, pady=6)
letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
row_frame = None
for i, ch in enumerate(letters):
    if i % 13 == 0:
        row_frame = Frame(buttons_outer)
        row_frame.pack(pady=3)
    b = Button(row_frame, text=ch, width=4, command=lambda c=ch: capture_action(c))
    b.pack(side=LEFT, padx=2)

# Control buttons
ctrls = Frame(root)
ctrls.pack(pady=8)
start_btn = Button(ctrls, text="Start (S)", command=start_camera, width=12, bg="#4CAF50", fg="white")
start_btn.pack(side=LEFT, padx=6)
stop_btn = Button(ctrls, text="Stop (T)", command=stop_camera, width=12, bg="#f0ad4e")
stop_btn.pack(side=LEFT, padx=6)
quit_btn = Button(ctrls, text="Quit (Q)", command=close_app, width=12, bg="#d9534f", fg="white")
quit_btn.pack(side=LEFT, padx=6)

# Footer instructions
footer = Label(root, text="Keyboard shortcuts: S=Start, T=Stop, Q=Quit, A..Z=Capture", font=("Times New Roman", 10))
footer.pack(pady=6)

# Bind keys and close protocol
root.bind("<Key>", on_keypress)
root.protocol("WM_DELETE_WINDOW", close_app)

# Start the GUI event loop
root.mainloop()
