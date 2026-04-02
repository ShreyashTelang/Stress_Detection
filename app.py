import cv2
import time
import numpy as np
import tensorflow as tf
from tkinter import *
from PIL import Image, ImageTk
from keystroke import get_keystroke_features
from mouse import get_mouse_features

model = tf.keras.models.load_model("emotion_model.h5")
emotion_map = ['Angry','Disgust','Fear','Happy','Sad','Surprise','Neutral']

def calculate_stress(emotion, typing_speed, mouse_speed):
    stress_score = 0
    if emotion in ['Angry', 'Fear', 'Sad']:
        stress_score += 2
    elif emotion in ['Surprise','Disgust']:
        stress_score += 1
    if typing_speed > 3:
        stress_score += 1
    if mouse_speed > 1000:
        stress_score += 1
    if stress_score >= 3:
        return "High Stress"
    elif stress_score == 2:
        return "Medium Stress"
    else:
        return "Low Stress"

root = Tk()
root.title("Stress Detection System")
root.geometry("800x600")

typing_label = Label(root, text="Typing Speed: ", font=("Arial", 14))
typing_label.pack()

stress_label = Label(root, text="Stress: ", font=("Arial", 14))
stress_label.pack()

video_label = Label(root)
video_label.pack()

cap = None
running = False

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

def start_camera():
    global cap, running
    cap = cv2.VideoCapture(0)
    running = True
    update_frame()

def stop_camera():
    global running
    running = False
    if cap:
        cap.release()

def update_frame():
    if not running:
        return

    ret, frame = cap.read()
    if not ret:
        return

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    avg_delay, typing_speed = get_keystroke_features()
    mouse_speed = get_mouse_features()

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (48,48))
        face = face / 255.0
        face = face.reshape(1,48,48,1)

        prediction = model.predict(face, verbose=0)
        emotion = emotion_map[np.argmax(prediction)]
        stress = calculate_stress(emotion, typing_speed, mouse_speed)

        typing_label.config(text=f"Typing Speed: {typing_speed:.2f}")
        stress_label.config(text=f"Stress: {stress}")

        cv2.rectangle(frame, (x,y), (x+w,y+h), (255,0,0), 2)

    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(frame)
    imgtk = ImageTk.PhotoImage(image=img)

    video_label.imgtk = imgtk
    video_label.configure(image=imgtk)

    root.after(10, update_frame)

Button(root, text="Start Camera", command=start_camera).pack()
Button(root, text="Stop Camera", command=stop_camera).pack()

root.mainloop()