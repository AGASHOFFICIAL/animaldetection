# Animal Detection - Webcam + ESP32 Servo + Buzzer + Telegram
# pip install ultralytics opencv-python torch torchvision requests pillow

import cv2
import torch
import torch.nn as nn
from torchvision import transforms, models
from ultralytics import YOLO
from PIL import Image
import requests
import time
import os

# ─── YOUR TELEGRAM DETAILS ─────────────────────
BOT_TOKEN = "8366967420:AAF9Jvt0TCVS7E4y_xUttnXK_IKqoIT0MzU"       # <- paste your new token here
CHAT_ID   = "6677437813"

# ─── ESP32 IP ──────────────────────────────────
ESP32_IP  = "10.240.117.24"        # <- update after ESP32 boots
ALERT_URL = "http://" + ESP32_IP + "/alert"
CLEAR_URL = "http://" + ESP32_IP + "/clear"

# ─── PATH ──────────────────────────────────────
MODEL_PATH = "C:/Users/agash/Downloads/tiger_lion_model/tiger_lion_best.pth"
SAVE_DIR   = "C:/Users/agash/Downloads/captures"
os.makedirs(SAVE_DIR, exist_ok=True)

# ─── SETTINGS ──────────────────────────────────
CLASS_NAMES = ["lion", "tiger"]
IMAGE_SIZE  = 224
DEVICE      = torch.device("cpu")
COOLDOWN    = 10

last_sent      = 0
animal_present = False

# ─── LOAD MODELS ───────────────────────────────
print("Loading YOLO...")
yolo = YOLO("yolov8n.pt")
print("Loading classifier...")
model = models.mobilenet_v3_small(weights=None)
model.classifier[3] = nn.Linear(model.classifier[3].in_features, 2)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()
print("All models ready!")
print("")

# ─── TRANSFORM ─────────────────────────────────
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# ─── CLASSIFY CROP ─────────────────────────────
def classify(crop):
    rgb    = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    img    = Image.fromarray(rgb)
    tensor = transform(img).unsqueeze(0)
    with torch.no_grad():
        out   = model(tensor)
        probs = torch.softmax(out, dim=1)[0]
    idx = int(probs.argmax())
    return CLASS_NAMES[idx], float(probs[idx])

# ─── SEND TELEGRAM ─────────────────────────────
def send_telegram(image_path, label, conf):
    global last_sent
    if time.time() - last_sent < COOLDOWN:
        return
    url     = "https://api.telegram.org/bot" + BOT_TOKEN + "/sendPhoto"
    caption = (
        "Animal Detected!\n\n"
        "Type      : " + label.upper() + "\n"
        "Confidence: " + str(round(conf * 100)) + "%\n"
        "Action    : Gate Opened + Buzzer ON\n"
        "Time      : " + time.strftime("%Y-%m-%d %H:%M:%S")
    )
    try:
        with open(image_path, "rb") as img:
            r = requests.post(
                url,
                data={"chat_id": CHAT_ID, "caption": caption},
                files={"photo": img},
                timeout=15,
            )
        if r.ok:
            print("[Telegram] Photo sent!")
        else:
            print("[Telegram] Error: " + r.text)
    except Exception as e:
        print("[Telegram] Failed: " + str(e))
    last_sent = time.time()

# ─── ESP32 ALERT (servo opens + buzzer beeps) ──
def send_esp32_alert(label):
    try:
        r = requests.get(ALERT_URL, params={"animal": label}, timeout=3)
        print("[ESP32] Alert sent -> servo opening + buzzer beeping")
    except Exception as e:
        print("[ESP32] Failed (is ESP32 connected?): " + str(e))

# ─── ESP32 CLEAR (servo closes + buzzer stops) ─
def send_esp32_clear():
    try:
        requests.get(CLEAR_URL, timeout=3)
        print("[ESP32] Clear sent -> servo closing")
    except Exception as e:
        print("[ESP32] Failed: " + str(e))

# ─── SAVE FRAME ────────────────────────────────
def save_frame(frame, label):
    filename = os.path.join(SAVE_DIR, label + "_" + str(int(time.time())) + ".jpg")
    cv2.imwrite(filename, frame)
    return filename

# ─── CAMERA ────────────────────────────────────
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("ERROR: Cannot open camera.")
    exit()

print("Camera running... Press Q to exit")
print("")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = yolo(frame, imgsz=640, verbose=False)

    detected_label = None
    detected_conf  = 0.0

    for box in results[0].boxes:
        cls_name = yolo.names[int(box.cls[0])]
        conf     = float(box.conf[0])

        if conf < 0.4:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        # Tiger/Lion via custom model
        if cls_name in ["cat", "dog", "zebra"]:
            crop = frame[max(0, y1):y2, max(0, x1):x2]
            if crop.size == 0:
                continue
            label, c = classify(crop)
            print("Custom model: " + label + " (" + str(round(c * 100)) + "%)")
            if c >= 0.40:
                final_label = label
                final_conf  = c
            else:
                final_label = cls_name
                final_conf  = conf

        # COCO wild animals
        elif cls_name in ["bear", "elephant", "giraffe", "horse", "cow", "sheep", "bird"]:
            final_label = cls_name
            final_conf  = conf
        else:
            continue

        # Draw box
        color = (0, 255, 0) if final_label in ["tiger", "lion"] else (255, 100, 0)
        text  = final_label + " " + str(round(final_conf * 100)) + "%"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, text, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        if final_conf > detected_conf:
            detected_label = final_label
            detected_conf  = final_conf

    # Animal detected
    if detected_label:
        cv2.putText(frame,
                    "! " + detected_label.upper() + " (" + str(round(detected_conf * 100)) + "%)",
                    (10, 35), cv2.FONT_HERSHEY_DUPLEX, 1.0, (0, 0, 255), 2)

        if not animal_present:
            print("DETECTED: " + detected_label.upper())
            filename = save_frame(frame, detected_label)
            send_esp32_alert(detected_label)                    # servo 0->90 + buzzer beep
            send_telegram(filename, detected_label, detected_conf)  # phone alert
        animal_present = True

    # No animal
    else:
        cv2.putText(frame, "Monitoring...",
                    (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 0), 2)
        if animal_present:
            send_esp32_clear()                                  # servo 90->0
        animal_present = False

    cv2.putText(frame, "YOLOv8 + Tiger/Lion | ESP32 Gate + Buzzer",
                (8, frame.shape[0] - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)

    cv2.imshow("Animal Detection + ESP32 Gate", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
send_esp32_clear()
print("Stopped.")