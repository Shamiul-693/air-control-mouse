"""
✋ Hand Gesture Laptop Controller
Compatible with MediaPipe 0.10.30+ (new API)
Python 3.13 compatible
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import HandLandmarkerOptions
import pyautogui
import numpy as np
import math
import time
import urllib.request
import os

# Safety
pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0

SCREEN_W, SCREEN_H = pyautogui.size()
CAM_W, CAM_H = 640, 480

prev_x, prev_y = 0, 0
SMOOTH = 5
last_click_time = 0
CLICK_DEBOUNCE = 0.4
last_scroll_y = None
SCROLL_SENSITIVITY = 3

current_gesture = "No hand detected"
gesture_color = (100, 100, 100)
latest_result = None

MODEL_PATH = "hand_landmarker.task"

def download_model():
    if not os.path.exists(MODEL_PATH):
        print("Downloading hand landmark model (~8MB)...")
        url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
        urllib.request.urlretrieve(url, MODEL_PATH)
        print("Model downloaded!")
    else:
        print("Model ready.")

def on_result(result, output_image, timestamp_ms):
    global latest_result
    latest_result = result

def get_finger_states(landmarks):
    tips = [4, 8, 12, 16, 20]
    states = []
    if landmarks[tips[0]].x < landmarks[tips[0] - 1].x:
        states.append(True)
    else:
        states.append(False)
    for i in range(1, 5):
        if landmarks[tips[i]].y < landmarks[tips[i] - 2].y:
            states.append(True)
        else:
            states.append(False)
    return states

def get_distance(p1, p2, w, h):
    x1, y1 = int(p1.x * w), int(p1.y * h)
    x2, y2 = int(p2.x * w), int(p2.y * h)
    return math.hypot(x2 - x1, y2 - y1)

def draw_landmarks_on_frame(frame, hand_landmarks_list):
    connections = [
        (0,1),(1,2),(2,3),(3,4),
        (0,5),(5,6),(6,7),(7,8),
        (0,9),(9,10),(10,11),(11,12),
        (0,13),(13,14),(14,15),(15,16),
        (0,17),(17,18),(18,19),(19,20),
        (5,9),(9,13),(13,17)
    ]
    h, w = frame.shape[:2]
    for hand_landmarks in hand_landmarks_list:
        points = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]
        for conn in connections:
            cv2.line(frame, points[conn[0]], points[conn[1]], (0, 200, 255), 2)
        for pt in points:
            cv2.circle(frame, pt, 5, (255, 255, 255), -1)
            cv2.circle(frame, pt, 3, (0, 150, 255), -1)

def main():
    global prev_x, prev_y, last_click_time, last_scroll_y
    global current_gesture, gesture_color

    download_model()

    options = HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.LIVE_STREAM,
        num_hands=1,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.7,
        min_tracking_confidence=0.7,
        result_callback=on_result,
    )

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)

    print("\nGesture Controller Started!")
    print("1 finger  -> MOVE mouse")
    print("2 fingers pinched -> LEFT click")
    print("Thumb+Index pinch -> RIGHT click")
    print("All 5 open -> SCROLL")
    print("Fist -> SCREENSHOT")
    print("Q -> Quit\n")

    with vision.HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int(time.time() * 1000)
            landmarker.detect_async(mp_image, timestamp_ms)

            now = time.time()

            if latest_result and latest_result.hand_landmarks:
                lm = latest_result.hand_landmarks[0]
                draw_landmarks_on_frame(frame, latest_result.hand_landmarks)

                fingers = get_finger_states(lm)
                finger_count = sum(fingers)
                ix = int(lm[8].x * w)
                iy = int(lm[8].y * h)

                if fingers == [False, True, False, False, False]:
                    current_gesture = "MOVE"
                    gesture_color = (0, 255, 100)
                    target_x = np.interp(ix, [50, w - 50], [0, SCREEN_W])
                    target_y = np.interp(iy, [50, h - 50], [0, SCREEN_H])
                    curr_x = prev_x + (target_x - prev_x) / SMOOTH
                    curr_y = prev_y + (target_y - prev_y) / SMOOTH
                    pyautogui.moveTo(curr_x, curr_y)
                    prev_x, prev_y = curr_x, curr_y
                    last_scroll_y = None
                    cv2.circle(frame, (ix, iy), 12, (0, 255, 100), -1)

                elif fingers == [False, True, True, False, False]:
                    dist = get_distance(lm[8], lm[12], w, h)
                    if dist < 40:
                        current_gesture = "LEFT CLICK"
                        gesture_color = (0, 150, 255)
                        if now - last_click_time > CLICK_DEBOUNCE:
                            pyautogui.click()
                            last_click_time = now
                    else:
                        current_gesture = "2 FINGERS (pinch to click)"
                        gesture_color = (0, 200, 200)
                    last_scroll_y = None

                elif fingers[0] and fingers[1] and not fingers[2] and not fingers[3]:
                    dist = get_distance(lm[4], lm[8], w, h)
                    if dist < 40:
                        current_gesture = "RIGHT CLICK"
                        gesture_color = (255, 100, 0)
                        if now - last_click_time > CLICK_DEBOUNCE:
                            pyautogui.rightClick()
                            last_click_time = now
                    else:
                        current_gesture = "PINCH (close = right click)"
                        gesture_color = (200, 150, 0)
                    last_scroll_y = None

                elif fingers == [True, True, True, True, True]:
                    current_gesture = "SCROLL"
                    gesture_color = (255, 200, 0)
                    my = int(lm[9].y * h)
                    if last_scroll_y is not None:
                        delta = last_scroll_y - my
                        if abs(delta) > 5:
                            pyautogui.scroll(int(delta / SCROLL_SENSITIVITY))
                    last_scroll_y = my

                elif finger_count == 0:
                    current_gesture = "SCREENSHOT"
                    gesture_color = (255, 50, 150)
                    if now - last_click_time > 1.5:
                        screenshot = pyautogui.screenshot()
                        filename = f"screenshot_{int(now)}.png"
                        screenshot.save(filename)
                        print(f"Screenshot saved: {filename}")
                        last_click_time = now
                    last_scroll_y = None

                else:
                    current_gesture = f"({finger_count} fingers)"
                    gesture_color = (180, 180, 180)
                    last_scroll_y = None
            else:
                current_gesture = "No hand detected"
                gesture_color = (100, 100, 100)

            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, 70), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
            cv2.putText(frame, "GESTURE CONTROLLER", (10, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.putText(frame, f">> {current_gesture}", (10, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, gesture_color, 2)
            cv2.putText(frame, "Q = Quit", (w - 100, h - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 100, 100), 1)

            cv2.imshow("Gesture Controller", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()
    print("Stopped.")

if __name__ == "__main__":
    main()