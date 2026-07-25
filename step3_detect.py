"""
STEP 3 — Combined Animal Detection
=====================================
YOLOv8n       → detects all COCO animals (elephant, bear, zebra, giraffe...)
MobileNetV3   → classifies tiger vs lion from cropped ROI

Your Telegram Chat ID and video path are already filled in.

Run AFTER step1_download.py and step2_train.py
"""

import cv2
import os
import json
import time
import requests
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
from datetime import datetime
from ultralytics import YOLO

# ─── YOUR CREDENTIALS ─────────────────────────────────────────────────────
TELEGRAM_BOT_TOKEN = "8366967420:AAF9Jvt0TCVS7E4y_xUttnXK_IKqoIT0MzU"    # ← paste your token here
TELEGRAM_CHAT_ID   = "6677437813"        # ✅ already filled

# ─── PATHS ────────────────────────────────────────────────────────────────
VIDEO_PATH   = r"C:\Users\agash\Downloads\files(2)\lion2.mp4"
MODEL_DIR    = r"C:\Users\agash\Downloads\tiger_lion_model"
CAPTURE_DIR  = r"C:\Users\agash\Downloads\animal_captures"

# ─── SETTINGS ─────────────────────────────────────────────────────────────
ALERT_COOLDOWN_SEC  = 10
YOLO_CONF           = 0.35
CLASSIF_CONF        = 0.60     # only call tiger/lion if >60% confident
FRAME_SKIP          = 2
IMAGE_SIZE          = 224
DEVICE              = torch.device("cpu")

os.makedirs(CAPTURE_DIR, exist_ok=True)

# COCO animals that YOLOv8 already knows well
COCO_WILD_ANIMALS = {
    "bear", "elephant", "zebra", "giraffe",
    "horse", "cow", "sheep", "bird"
}

# These COCO classes → send to our custom classifier (could be tiger/lion)
RECLASSIFY_CLASSES = {"cat", "dog"}   # large cats misidentified as cat/dog

COLORS = {
    "tiger"   : (0,   100, 255),
    "lion"    : (0,   200, 255),
    "bear"    : (50,   50, 255),
    "elephant": (200, 180,   0),
    "zebra"   : (200, 200, 200),
    "giraffe" : (0,   180, 255),
    "bird"    : (0,   200, 100),
    "horse"   : (180, 100,   0),
    "cow"     : (100, 200,   0),
    "sheep"   : (200, 200, 100),
}
DEFAULT_COLOR = (0, 200, 200)

# ─── LOAD YOLOV8 ──────────────────────────────────────────────────────────
print("[1/2] Loading YOLOv8n...")
yolo = YOLO("yolov8n.pt")
print("      Done.")

# ─── LOAD CUSTOM TIGER/LION MODEL ─────────────────────────────────────────
print("[2/2] Loading Tiger/Lion classifier...")
with open(os.path.join(MODEL_DIR, "model_meta.json")) as f:
    meta = json.load(f)
CLASS_NAMES = meta["class_names"]   # ["lion", "tiger"]

custom_model = models.mobilenet_v3_small(weights=None)
custom_model.classifier[3] = nn.Linear(
    custom_model.classifier[3].in_features, 2)
custom_model.load_state_dict(
    torch.load(os.path.join(MODEL_DIR, "tiger_lion_best.pth"),
               map_location=DEVICE))
custom_model.eval()
print("      Done.\n")

# ─── TRANSFORMS ───────────────────────────────────────────────────────────
preprocess = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])

def classify_tiger_lion(crop_bgr):
    """Returns (label, confidence) — tiger or lion."""
    rgb    = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    img    = Image.fromarray(rgb)
    tensor = preprocess(img).unsqueeze(0)
    with torch.no_grad():
        out   = custom_model(tensor)
        probs = torch.softmax(out, dim=1)[0]
    idx  = int(probs.argmax())
    return CLASS_NAMES[idx], float(probs[idx])

# ─── ALERT HELPERS ────────────────────────────────────────────────────────
last_alert_time = 0

def save_frame(frame):
    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(CAPTURE_DIR, f"animal_{ts}.jpg")
    cv2.imwrite(path, frame)
    return path

def send_telegram_photo(path, caption):
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendPhoto"
    try:
        with open(path, "rb") as f:
            r = requests.post(url,
                              data={"chat_id": TELEGRAM_CHAT_ID,
                                    "caption": caption, "parse_mode": "HTML"},
                              files={"photo": f}, timeout=15)
        print("[Telegram] Sent." if r.ok else f"[Telegram] Error: {r.text}")
    except Exception as e:
        print(f"[Telegram] Failed: {e}")

def trigger_alert(frame, label, conf):
    global last_alert_time
    now = time.time()
    if now - last_alert_time < ALERT_COOLDOWN_SEC:
        return
    last_alert_time = now
    print(f"\n DETECTED: {label.upper()} ({conf:.0%})")
    path    = save_frame(frame)
    caption = (
        f"🐾 <b>ANIMAL DETECTED</b>\n\n"
        f"Animal : <b>{label.upper()}</b>\n"
        f"Conf   : {conf:.0%}\n"
        f"Model  : {'Custom (Tiger/Lion)' if label in ['tiger','lion'] else 'YOLOv8 COCO'}\n"
        f"Time   : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    )
    send_telegram_photo(path, caption)

# ─── MAIN LOOP ────────────────────────────────────────────────────────────
print(f"Opening video: {VIDEO_PATH}")
print("Press Q to quit\n")

cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    raise RuntimeError("Cannot open video file.")

cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

frame_count    = 0
animal_present = False

while True:
    ret, frame = cap.read()
    if not ret:
        print("Video ended.")
        break

    frame_count += 1
    if frame_count % FRAME_SKIP != 0:
        cv2.imshow("Animal Detection (Tiger+Lion+COCO)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        continue

    results = yolo(frame, verbose=False, imgsz=640)

    detected_animal = None
    detected_conf   = 0.0

    for box in results[0].boxes:
        cls_id   = int(box.cls[0])
        cls_name = yolo.names[cls_id]
        conf     = float(box.conf[0])

        if conf < YOLO_CONF:
            continue

        # Scale box back to full frame
        sx = frame.shape[1] / 320
        sy = frame.shape[0] / 240
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        x1, x2 = int(x1*sx), int(x2*sx)
        y1, y2 = int(y1*sy), int(y2*sy)

        # Decide label
        if cls_name in COCO_WILD_ANIMALS:
            # Use COCO label directly
            final_label = cls_name
            final_conf  = conf

        elif cls_name in RECLASSIFY_CLASSES:
            # Could be tiger or lion — run custom classifier
            crop = frame[max(0,y1):y2, max(0,x1):x2]
            if crop.size == 0:
                continue
            tl_label, tl_conf = classify_tiger_lion(crop)
            if tl_conf >= CLASSIF_CONF:
                final_label = tl_label   # tiger or lion
                final_conf  = tl_conf
            else:
                final_label = cls_name   # not confident — keep COCO label
                final_conf  = conf
        else:
            continue

        color      = COLORS.get(final_label, DEFAULT_COLOR)
        label_text = f"{final_label}  {final_conf:.0%}"
        cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        cv2.rectangle(frame, (x1, y1-th-8), (x1+tw+4, y1), color, -1)
        cv2.putText(frame, label_text, (x1+2, y1-4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 2)

        if final_conf > detected_conf:
            detected_animal = final_label
            detected_conf   = final_conf

    # Status bar
    if detected_animal:
        cv2.putText(frame,
                    f"! {detected_animal.upper()}  ({detected_conf:.0%})",
                    (10, 35), cv2.FONT_HERSHEY_DUPLEX, 1.0, (0,0,255), 2)
        if not animal_present:
            trigger_alert(frame, detected_animal, detected_conf)
        animal_present = True
    else:
        cv2.putText(frame, "Monitoring...",
                    (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,200,0), 2)
        animal_present = False

    cv2.putText(frame, "YOLOv8 + Tiger/Lion Custom Model",
                (8, frame.shape[0]-8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150,150,150), 1)

    cv2.imshow("Animal Detection (Tiger+Lion+COCO)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
print("Done. Captures saved to:", CAPTURE_DIR)
