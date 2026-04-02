import cv2
import time
import numpy as np
import tensorflow as tf
from keystroke import get_keystroke_features
from mouse import get_mouse_features

analysis_duration = 1
display_duration = 3

phase = "analyze"
start_time = time.time()

emotion_buffer = []
stress_buffer = []

final_emotion = "Analyzing..."
final_stress = ""

model = tf.keras.models.load_model("emotion_model.h5")
emotion_map = ['Angry','Disgust','Fear','Happy','Sad','Surprise','Neutral']

def calculate_stress(emotion, typing_speed, mouse_speed):
    stress_score = 0
    if emotion in ['Angry', 'Fear']:
        stress_score += 2
    elif emotion in ['Sad', 'Surprise']:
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

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        break
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    avg_delay, typing_speed = get_keystroke_features()
    mouse_speed = get_mouse_features()
    current_time = time.time()

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (48,48))
        face = face / 255.0
        face = face.reshape(1,48,48,1)
        prediction = model.predict(face, verbose=0)
        emotion = emotion_map[np.argmax(prediction)]
        stress = calculate_stress(emotion, typing_speed, mouse_speed)

        if phase == "analyze":
            emotion_buffer.append(emotion)
            stress_buffer.append(stress)
            final_emotion = "Analyzing..."
            final_stress = "Please wait"
            if current_time - start_time >= analysis_duration:
                if emotion_buffer:
                    final_emotion = max(set(emotion_buffer), key=emotion_buffer.count)
                    final_stress = max(set(stress_buffer), key=stress_buffer.count)
                phase = "display"
                start_time = current_time
                emotion_buffer = []
                stress_buffer = []

        elif phase == "display":
            if current_time - start_time >= display_duration:
                phase = "analyze"
                start_time = current_time
        cv2.rectangle(frame, (x,y), (x+w,y+h), (255,0,0), 2)
        cv2.putText(frame, f"{final_emotion} | {final_stress}", (x, y-40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        cv2.putText(frame, f"Typing: {typing_speed:.2f}", (x, y-20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)
        cv2.putText(frame, f"Mouse: {mouse_speed:.2f}", (x, y+h+20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)
    cv2.putText(frame, f"Mode: {phase}", (10,30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
    cv2.imshow("Stress Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()