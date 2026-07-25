# Quickstart — Low-End Laptop (4GB RAM, No GPU)

## 1. Install (run once)
```
pip install ultralytics opencv-python requests pillow
```
Model auto-downloads (~6 MB) on first run. That's it.

---

## 2. Set your credentials (3 places, same values)

Open `animal_detection_lite.py` and `esp32_lite.ino`, fill in:

| What              | Where to get it                                    |
|-------------------|----------------------------------------------------|
| ESP32_IP          | Shown in Arduino Serial Monitor after ESP32 boots  |
| TELEGRAM_BOT_TOKEN| @BotFather on Telegram → /newbot                   |
| TELEGRAM_CHAT_ID  | Visit api.telegram.org/bot<TOKEN>/getUpdates → id  |

---

## 3. Run order

```bash
# Test Telegram first
python telegram_lite.py

# Then start the detector
python animal_detection_lite.py
```

---

## RAM / CPU savings applied

| Optimization               | Effect                        |
|----------------------------|-------------------------------|
| YOLOv8n (nano model)       | Smallest YOLO, ~6MB           |
| Inference at 320×240       | 4× less pixels to process     |
| Process every 2nd frame    | Halves CPU load               |
| Display at 800px wide      | Less screen RAM               |
| No training / no PyTorch   | Saves ~1.5 GB RAM             |

Expected RAM usage: ~800 MB total (well within 4 GB)
Expected CPU: 30–60% on a dual-core laptop

---

## Wiring

```
ESP32 GPIO2 → LED → 220Ω resistor → GND
ESP32 GPIO4 → Buzzer(+) → Buzzer(−) → GND
```

---

## Animals detected (pre-trained COCO classes)

bear · elephant · zebra · giraffe · horse · cow · sheep · bird · cat · dog
