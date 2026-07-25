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
BOT_TOKEN = "8366967420:AAF9Jvt0TCVS7E4y_xUttnXK_IKqoIT0MzU"
CHAT_ID = "6677437813"

# ─── PATH ─────────────────────────────────────
MODEL_PATH = "C:/Users/agash/Downloads/tiger_lion_model/tiger_lion_best.pth"
SAVE_DIR = "C:/Users/agash/Downloads/captures"

os.makedirs(SAVE_DIR, exist_ok=True)

# ─── SETTINGS ─────────────────────────────────
CLASS_NAMES = ["lion", "tiger"]
IMAGE_SIZE = 224
DEVICE = torch.device("cpu")
COOLDOWN = 10   # seconds between alerts

last_sent = 0

# ─── LOAD MODELS ──────────────────────────────
print("Loading YOLO...")
yolo = YOLO("yolov8n.pt")

print("Loading classifier...")
model = models.mobilenet_v3_small(weights=None)
model.classifier[3] = nn.Linear(model.classifier[3].in_features, 2)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

# ─── TRANSFORM ────────────────────────────────
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])

def classify(crop):
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb)
    tensor = transform(img).unsqueeze(0)

    with torch.no_grad():
        out = model(tensor)
        probs = torch.softmax(out, dim=1)[0]

    idx = int(probs.argmax())
    return CLASS_NAMES[idx], float(probs[idx])

def send_telegram(image_path, label, conf):
    global last_sent
    if time.time() - last_sent < COOLDOWN:
        return

    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"

    caption = f"🚨 Animal Detected!\n\nType: {label}\nConfidence: {conf:.2%}"

    with open(image_path, "rb") as img:
        requests.post(url,
                      data={"chat_id": CHAT_ID, "caption": caption},
                      files={"photo": img})

    print("📩 Sent to Telegram")
    last_sent = time.time()

# ─── CAMERA ───────────────────────────────────
cap = cv2.VideoCapture(0)
print("Camera running... Press Q to exit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = yolo(frame, imgsz=640, verbose=False)

    for box in results[0].boxes:
        cls_name = yolo.names[int(box.cls[0])]
        conf = float(box.conf[0])

        if conf < 0.4:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        if cls_name in ["cat", "dog"]:
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            label, c = classify(crop)

            # SAVE IMAGE
            filename = os.path.join(SAVE_DIR, f"{label}.jpg")
            cv2.imwrite(filename, frame)

            # SEND TELEGRAM
            send_telegram(filename, label, c)

            text = f"{label} {c:.2%}"
            color = (0,255,0)
        else:
            text = f"{cls_name} {conf:.2%}"
            color = (255,0,0)

        cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
        cv2.putText(frame, text, (x1, y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    cv2.imshow("AI Animal Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()