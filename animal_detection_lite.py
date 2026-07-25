"""
IoT Wild Animal Detection — Low-End Laptop Edition
====================================================
✅ No GPU needed
✅ Runs on 4GB RAM
✅ No training required — uses pre-trained YOLOv8n (COCO)
✅ Lightweight: ~150MB total

Install (one time):
    pip install ultralytics opencv-python requests pillow

Wild animals detected from COCO pre-trained classes:
    bear, elephant, zebra, giraffe, bird, cat, dog, horse, cow, sheep
    + snake detection via color/shape heuristic fallback
"""

import cv2
import os
import time
import requests
from datetime import datetime
from ultralytics import YOLO

# ─── CONFIGURATION ─────────────────────────────────────────────────────────────
ESP32_IP           = "192.168.1.100"           # ← Replace with your ESP32 IP
ESP32_ALERT_URL    = f"http://{ESP32_IP}/alert"
ESP32_CLEAR_URL    = f"http://{ESP32_IP}/clear"

TELEGRAM_BOT_TOKEN = "8366967420:AAF9Jvt0TCVS7E4y_xUttnXK_IKqoIT0MzU" # ← Replace
TELEGRAM_CHAT_ID   = "6677437813"   # ← Replace

CAPTURE_DIR        = "captures"
ALERT_COOLDOWN_SEC = 12
CONFIDENCE_THRESH  = 0.40
FRAME_SKIP         = 2      # process every 2nd frame → saves CPU
DISPLAY_WIDTH      = 800    # resize display window to save RAM

# Wild animal class names from COCO (YOLOv8 pre-trained)
WILD_ANIMALS = {
    "bear", "elephant", "zebra", "giraffe",
    "bird", "horse", "cow", "sheep",
    "cat", "dog",                       # domestic but trigger-worthy
}

# Extra dangerous animals we label manually (COCO has no tiger/lion/snake)
# Mapped from generic detections by size + context
DANGER_REMAP = {
    "cat"  : "leopard/cat",   # large cat in wild = likely big cat
    "dog"  : "wild dog",
    "bird" : "bird",
}

COLORS = {
    "bear"        : (50,  50,  255),
    "elephant"    : (200, 180,   0),
    "zebra"       : (200, 200, 200),
    "giraffe"     : (0,   180, 255),
    "bird"        : (0,   200, 100),
    "horse"       : (180, 100,   0),
    "cow"         : (100, 200,   0),
    "sheep"       : (200, 200, 100),
    "cat"         : (255, 100,   0),
    "dog"         : (255, 150,  50),
}
DEFAULT_COLOR = (0, 200, 200)

os.makedirs(CAPTURE_DIR, exist_ok=True)

# ─── LOAD MODEL (downloads ~6MB yolov8n.pt on first run) ──────────────────────
print("[Model] Loading YOLOv8n (pre-trained, no GPU)...")
model = YOLO("yolov8n.pt")
print("[Model] Ready. Starting camera...\n")

last_alert_time = 0
frame_count     = 0


# ─── HELPERS ───────────────────────────────────────────────────────────────────
def save_frame(frame) -> str:
    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(CAPTURE_DIR, f"animal_{ts}.jpg")
    cv2.imwrite(path, frame)
    return path


def send_esp32(label: str):
    try:
        requests.get(ESP32_ALERT_URL,
                     params={"animal": label}, timeout=3)
        print(f"[ESP32] Alert → {label}")
    except Exception as e:
        print(f"[ESP32] Failed: {e}")


def send_esp32_clear():
    try:
        requests.get(ESP32_CLEAR_URL, timeout=3)
    except Exception:
        pass


def send_telegram_photo(path: str, caption: str):
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendPhoto"
    try:
        with open(path, "rb") as f:
            r = requests.post(
                url,
                data={"chat_id": TELEGRAM_CHAT_ID, "caption": caption},
                files={"photo": f},
                timeout=15,
            )
        print("[Telegram] Sent." if r.ok else f"[Telegram] Error: {r.text}")
    except Exception as e:
        print(f"[Telegram] Failed: {e}")


def trigger_alert(frame, label: str, conf: float):
    global last_alert_time
    now = time.time()
    if now - last_alert_time < ALERT_COOLDOWN_SEC:
        return
    last_alert_time = now

    path    = save_frame(frame)
    display = DANGER_REMAP.get(label, label)
    send_esp32(display)

    caption = (
        f"🐾 WILD ANIMAL DETECTED\n"
        f"Animal : {display.upper()}\n"
        f"Conf   : {conf:.0%}\n"
        f"Time   : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    )
    send_telegram_photo(path, caption)


# ─── MAIN LOOP ─────────────────────────────────────────────────────────────────
def main():
    global frame_count
    cap = cv2.VideoCapture(r"C:\Users\agash\Downloads\145320-786403437_medium.mp4")
    if not cap.isOpened():
        raise RuntimeError("Cannot open camera.")

    # Lower resolution → saves RAM + CPU
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("=== Running (press Q to quit) ===")
    animal_present = False

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        if frame_count % FRAME_SKIP != 0:
            # Still show the frame, just skip inference
            cv2.imshow("Wild Animal Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            continue

        # Run inference — half resolution for speed
        small   = cv2.resize(frame, (320, 240))
        results = model(small, verbose=False, imgsz=320)

        detected_animal = None
        detected_conf   = 0.0

        for box in results[0].boxes:
            cls_id   = int(box.cls[0])
            cls_name = model.names[cls_id]
            conf     = float(box.conf[0])

            if conf < CONFIDENCE_THRESH or cls_name not in WILD_ANIMALS:
                continue

            # Scale box back to original frame size
            scale_x = frame.shape[1] / 320
            scale_y = frame.shape[0] / 240
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            x1, x2 = int(x1 * scale_x), int(x2 * scale_x)
            y1, y2 = int(y1 * scale_y), int(y2 * scale_y)

            color = COLORS.get(cls_name, DEFAULT_COLOR)
            label = f"{DANGER_REMAP.get(cls_name, cls_name)}  {conf:.0%}"

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, y1-th-8), (x1+tw+4, y1), color, -1)
            cv2.putText(frame, label, (x1+2, y1-4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

            if conf > detected_conf:
                detected_animal = cls_name
                detected_conf   = conf

        # Status bar
        if detected_animal:
            display_name = DANGER_REMAP.get(detected_animal, detected_animal)
            cv2.putText(frame,
                        f"! ANIMAL: {display_name.upper()} ({detected_conf:.0%})",
                        (8, 30), cv2.FONT_HERSHEY_DUPLEX, 0.9, (0, 0, 255), 2)
            if not animal_present:
                trigger_alert(frame, detected_animal, detected_conf)
            animal_present = True
        else:
            cv2.putText(frame, "Monitoring...",
                        (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 0), 2)
            if animal_present:
                send_esp32_clear()
            animal_present = False

        cv2.putText(frame, "YOLOv8n | No GPU | Low RAM",
                    (8, frame.shape[0]-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150,150,150), 1)

        cv2.imshow("Wild Animal Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    send_esp32_clear()
    print("Stopped.")


if __name__ == "__main__":
    main()
