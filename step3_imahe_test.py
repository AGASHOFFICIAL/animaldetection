import cv2
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image

# ─── PATHS ─────────────────────────────
IMAGE_PATH = r"C:\Users\agash\Downloads\files(2)\lion_107.jpg" # ← put your image here
MODEL_PATH = "C:/Users/agash/Downloads/tiger_lion_model/tiger_lion_best.pth"

# ─── SETTINGS ──────────────────────────
CLASS_NAMES = ["lion", "tiger"]
IMAGE_SIZE = 224
DEVICE = torch.device("cpu")

# ─── LOAD MODEL ────────────────────────
model = models.mobilenet_v3_small(weights=None)
model.classifier[3] = nn.Linear(model.classifier[3].in_features, 2)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

# ─── TRANSFORM ─────────────────────────
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])

# ─── LOAD IMAGE ────────────────────────
img = Image.open(IMAGE_PATH).convert("RGB")
tensor = transform(img).unsqueeze(0)

# ─── PREDICT ───────────────────────────
with torch.no_grad():
    output = model(tensor)
    probs = torch.softmax(output, dim=1)[0]

idx = int(probs.argmax())
label = CLASS_NAMES[idx]
confidence = float(probs[idx])

# ─── RESULT ────────────────────────────
print(f"\nPrediction: {label.upper()}")
print(f"Confidence: {confidence:.2%}")

# Show image
cv_img = cv2.imread(IMAGE_PATH)
cv2.putText(cv_img, f"{label} {confidence:.2%}", (20,40),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
cv2.imshow("Result", cv_img)
cv2.waitKey(0)
cv2.destroyAllWindows()