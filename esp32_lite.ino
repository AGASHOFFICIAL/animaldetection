/*
 * ESP32 Animal Alert — Lite Edition
 * ===================================
 * Libraries needed (Arduino IDE → Library Manager):
 *   - ArduinoJson  by Benoit Blanchon (v6.x)
 *   WiFi + WebServer + HTTPClient are built into ESP32 core.
 *
 * Board: ESP32 Dev Module
 */

#include <WiFi.h>
#include <WebServer.h>
#include <HTTPClient.h>
#include <ArduinoJson.h>

#define LED_PIN    2
#define BUZZER_PIN 4

const char* WIFI_SSID      = "YOUR_WIFI_SSID";         // ← Replace
const char* WIFI_PASSWORD  = "YOUR_WIFI_PASSWORD";      // ← Replace
const char* TG_BOT_TOKEN   = "YOUR_TELEGRAM_BOT_TOKEN"; // ← Replace
const char* TG_CHAT_ID     = "YOUR_TELEGRAM_CHAT_ID";   // ← Replace

WebServer server(80);
bool      alertActive   = false;
String    animalName    = "";
unsigned long alertTime = 0;
const unsigned long AUTO_CLEAR_MS = 15000;

void telegramText(const String& msg) {
  if (WiFi.status() != WL_CONNECTED) return;
  HTTPClient http;
  http.begin("https://api.telegram.org/bot" + String(TG_BOT_TOKEN) + "/sendMessage");
  http.addHeader("Content-Type", "application/json");
  StaticJsonDocument<256> doc;
  doc["chat_id"]   = TG_CHAT_ID;
  doc["text"]      = msg;
  doc["parse_mode"]= "HTML";
  String body; serializeJson(doc, body);
  http.POST(body);
  http.end();
}

void alertOn(const String& animal) {
  alertActive = true;
  animalName  = animal;
  alertTime   = millis();
  digitalWrite(LED_PIN, HIGH);
  for (int i = 0; i < 3; i++) {
    digitalWrite(BUZZER_PIN, HIGH); delay(200);
    digitalWrite(BUZZER_PIN, LOW);  delay(100);
  }
  telegramText("🚨 <b>ANIMAL ALERT</b>\nAnimal: <b>" + animal + "</b>\nIP: " + WiFi.localIP().toString());
  Serial.println("[ALERT ON] " + animal);
}

void alertOff() {
  alertActive = false;
  animalName  = "";
  digitalWrite(LED_PIN,    LOW);
  digitalWrite(BUZZER_PIN, LOW);
  Serial.println("[ALERT OFF]");
}

void setup() {
  Serial.begin(115200);
  pinMode(LED_PIN,    OUTPUT);
  pinMode(BUZZER_PIN, OUTPUT);
  digitalWrite(LED_PIN,    LOW);
  digitalWrite(BUZZER_PIN, LOW);

  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.print("Connecting WiFi");
  while (WiFi.status() != WL_CONNECTED) {
    delay(500); Serial.print(".");
    digitalWrite(LED_PIN, !digitalRead(LED_PIN));
  }
  digitalWrite(LED_PIN, LOW);
  Serial.println("\nConnected! IP: " + WiFi.localIP().toString());

  server.on("/alert", []() {
    String a = server.hasArg("animal") ? server.arg("animal") : "unknown";
    alertOn(a);
    server.send(200, "application/json", "{\"status\":\"ok\",\"animal\":\"" + a + "\"}");
  });
  server.on("/clear", []() {
    alertOff();
    server.send(200, "application/json", "{\"status\":\"cleared\"}");
  });
  server.on("/status", []() {
    String j = "{\"alert\":" + String(alertActive?"true":"false") +
               ",\"animal\":\"" + animalName + "\"}";
    server.send(200, "application/json", j);
  });
  server.on("/", []() {
    server.send(200, "text/html",
      "<b>ESP32 Animal Alert</b><br>IP: " + WiFi.localIP().toString() +
      "<br>Alert: " + (alertActive ? animalName : "none"));
  });
  server.begin();

  telegramText("✅ <b>ESP32 Online</b>\nIP: " + WiFi.localIP().toString());
  digitalWrite(BUZZER_PIN, HIGH); delay(100); digitalWrite(BUZZER_PIN, LOW);
}

void loop() {
  server.handleClient();

  if (alertActive && millis() - alertTime > AUTO_CLEAR_MS)
    alertOff();

  if (alertActive) {
    static unsigned long b = 0;
    if (millis() - b > 400) {
      digitalWrite(LED_PIN, !digitalRead(LED_PIN));
      b = millis();
    }
  }
}
