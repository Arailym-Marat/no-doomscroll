import os
import cv2
import time
import urllib.request
import threading
import tkinter as tk
from tkinter import ttk
import pygame
import statistics
import winsound

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from ultralytics import YOLO

pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
model = YOLO('yolov8n.pt')

model_path = 'face_landmarker.task'
if not os.path.exists(model_path):
    print("Downloading face model...")
    url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
    urllib.request.urlretrieve(url, model_path)
    print("Model downloaded!")

base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE,
    num_faces=1
)
detector = vision.FaceLandmarker.create_from_options(options)

ALERT_THRESHOLD = 4.0
GAZE_DOWN_THRESHOLD = 0.0025
gaze_history = []
HISTORY_SIZE = 10

popup_active = False
doomscroll_start_time = None

def trigger_popup():
    global popup_active, doomscroll_start_time
    popup_active = True

    sound_playing = False
    try:
        if os.path.exists("alarm.wav"):
            alarm_sound = pygame.mixer.Sound("alarm.wav")
            alarm_sound.set_volume(1.0)
            alarm_sound.play(loops=-1)
            sound_playing = True
            print("Playing alarm.wav")
        else:
            print("alarm.wav not found → using system beep")
            winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
    except Exception as e:
        print(f"Sound error: {e}")
        winsound.Beep(800, 300)

    root = tk.Tk()
    root.title("ПРОДУКТИВНОСТЬ ПОД УГРОЗОЙ")
    root.attributes("-topmost", True)
    root.geometry("460x520")
    root.configure(bg="#1a1a1a")

    if os.path.exists("warning.png"):
        try:
            img = tk.PhotoImage(file="warning.png")
            tk.Label(root, image=img, bg="#1a1a1a").pack(pady=15)
            root.img_ref = img
            print("warning.png loaded successfully")
        except Exception as e:
            print(f"Image load error: {e}")
    else:
        print("warning.png not found → showing emoji")
        tk.Label(root, text="⚠️", font=("Arial", 100), bg="#1a1a1a", fg="#ff4444").pack(pady=20)

    tk.Label(root, text="Обнаружен думскроллинг!\nХватит залипать, вернись к работе!", 
             font=("Arial", 14, "bold"), bg="#1a1a1a", fg="white", justify="center").pack(pady=10)

    def close_popup():
        global popup_active, doomscroll_start_time
        if 'alarm_sound' in locals():
            alarm_sound.stop()
        pygame.mixer.stop()
        winsound.PlaySound(None, winsound.SND_PURGE)
        popup_active = False
        doomscroll_start_time = None
        root.destroy()

    ttk.Button(root, text="Работать", command=close_popup, width=30).pack(pady=20)
    root.mainloop()


cap = cv2.VideoCapture(0)
print("Мониторинг запущен. Нажми 'q' для выхода.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    phone_detected = False
    gaze_downward = False

    results = model(frame, verbose=False)
    for result in results:
        for box in result.boxes:
            if model.names[int(box.cls)] == "cell phone":
                phone_detected = True
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    detection_result = detector.detect(mp_image)

    if detection_result.face_landmarks:
        landmarks = detection_result.face_landmarks[0]

        LEFT_IRIS, RIGHT_IRIS = 468, 473
        LEFT_TOP, LEFT_BOTTOM = 159, 145
        RIGHT_TOP, RIGHT_BOTTOM = 386, 374

        def get_ratio(iris, top, bottom):
            iris_y = landmarks[iris].y
            top_y = landmarks[top].y
            bottom_y = landmarks[bottom].y
            height = bottom_y - top_y
            return (iris_y - top_y) / height if height > 0.001 else 0.0

        left_r = get_ratio(LEFT_IRIS, LEFT_TOP, LEFT_BOTTOM)
        right_r = get_ratio(RIGHT_IRIS, RIGHT_TOP, RIGHT_BOTTOM)
        current = (left_r + right_r) / 2

        gaze_history.append(current)
        if len(gaze_history) > HISTORY_SIZE:
            gaze_history.pop(0)

        avg_ratio = statistics.mean(gaze_history)

        cv2.putText(frame, f"Eye ratio: {avg_ratio:.4f} (thresh: {GAZE_DOWN_THRESHOLD})", 
                    (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        if avg_ratio > GAZE_DOWN_THRESHOLD:
            gaze_downward = True

    if phone_detected and gaze_downward:
        if doomscroll_start_time is None:
            doomscroll_start_time = time.time()

        elapsed = time.time() - doomscroll_start_time
        cv2.putText(frame, f"DOOMSCROLL: {int(elapsed)}s", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3)

        if elapsed > ALERT_THRESHOLD and not popup_active:
            threading.Thread(target=trigger_popup, daemon=True).start()
    else:
        if not popup_active:
            doomscroll_start_time = None
            cv2.putText(frame, "STATUS: WORKING", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

    cv2.imshow('Productivity Monitor - Laptop Mode (Q - выход)', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()