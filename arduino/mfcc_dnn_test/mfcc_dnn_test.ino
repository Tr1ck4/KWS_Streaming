#include <Arduino.h>
#include <driver/i2s.h>
#include <arduinoFFT.h>
#include <ArduTFLite.h>
#include <WiFi.h>
#include <HTTPClient.h>
#include <Update.h>
#include <ArduinoJson.h>
#include <ArduinoWebsockets.h>
#include <SPIFFS.h>
#include <Preferences.h>


#include "dnn_int8_data_v1.h" //model header source

#define SAMPLE_RATE     16000
#define FFT_SIZE        1024
#define WINDOW_SIZE     640        // 40ms
#define WINDOW_STRIDE   320        // 20ms
#define MEL_BINS        40
#define MFCC_COUNT      20

#define I2S_WS          25
#define I2S_SD          33
#define I2S_SCK         32

// // State buffer sizes (from model inspection)
#define STATE0_SIZE        (1*49*64) 

using namespace websockets;
WebsocketsClient client;  


// Replace with your Wi-Fi credentials
const char* ssid = ""; // Wifi name
const char* password = ""; //Wifi password 


// Replace with your PC/server IP
char* serverBaseUrl = "";
String otaUrl = String(serverBaseUrl) + "/update";
const char* OTA_UPDATE_URL = otaUrl.c_str();

const char* versionFilePath = "/version.txt";


unsigned long lastOtaCheck = 0;
const unsigned long otaCheckInterval = 60 * 1000UL;  


float hannWindow[WINDOW_SIZE];
float audioFloat[WINDOW_SIZE];
int16_t audioRaw[WINDOW_SIZE];

// FFT buffers
float vReal[FFT_SIZE];
float vImag[FFT_SIZE];

// Mel & MFCC
float melEnergies[MEL_BINS];
float mfccs[MFCC_COUNT];

TfLiteTensor* input_states[1];
TfLiteTensor* output_states[1];

ArduinoFFT<float> FFT = ArduinoFFT<float>(vReal, vImag, FFT_SIZE, SAMPLE_RATE);

constexpr int kTensorArenaSize = 24 * 1024;
alignas(16) uint8_t tensor_arena[kTensorArenaSize];

const tflite::Model* model;
tflite::MicroInterpreter* interpreter;
TfLiteTensor* input_tensor;
TfLiteTensor* output_tensor;
tflite::AllOpsResolver resolver;

const char* labels[] = {"_silence_", "_unknown_", "yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"}; // Change on use
const int numLabels = sizeof(labels) / sizeof(labels[0]);

void sendPlainPayload(const String& msg) {
    DynamicJsonDocument doc(256);
    doc["deviceId"] = getDeviceId();  
    doc["message"] = msg;

    String payload;
    serializeJson(doc, payload);
    client.send(payload);
}

String getDeviceId() {
  uint64_t chipid = ESP.getEfuseMac();
  char id[17];
  snprintf(id, sizeof(id), "%04X%08X", (uint16_t)(chipid>>32), (uint32_t)chipid);
  return String(id);
}

String readStoredVersion() {
  Preferences preferences;
  if (preferences.begin("ota", true)) {
    String version = preferences.getString("version", "v0.0.0");
    preferences.end();
    Serial.println("Read version from NVS: " + version);
    return version;
  } else {
    Serial.println("Failed to read preferences");
    return "v0.0.0";
  }
}

void writeStoredVersion(String version) {
  Preferences preferences;
  if (preferences.begin("ota", false)) {
    preferences.putString("version", version);
    preferences.end();
    Serial.println("✅ Version saved in NVS: " + version);
  } else {
    Serial.println("❌ Failed to open preferences");
  }
}

void checkForOTAUpdate() {
  String currentVersion = readStoredVersion();
  currentVersion.trim();

  String checkUrl = serverBaseUrl + String("/current?version=") + currentVersion;
  HTTPClient http;
  http.begin(checkUrl);
  int httpCode = http.GET();

  if (httpCode != 200) {
    Serial.printf("Version check failed. HTTP code: %d\n", httpCode);
    http.end();
    return;
  }

  String payload = http.getString();
  http.end();

  // Parse JSON response
  DynamicJsonDocument doc(1024);
  DeserializationError error = deserializeJson(doc, payload);

  if (error) {
    sendPlainPayload("Failed to parse JSON");
    Serial.println("Failed to parse JSON");
    return;
  }

  bool updateAvailable = doc["update"];
  if (!updateAvailable) {
    Serial.println("Model is up to date.");
    return;
  }

  // Extract info
  String newVersion = doc["version"];
  String filename = doc["filename"];
  String downloadUrl = serverBaseUrl + String(doc["downloadUrl"]);

  sendPlainPayload("New version available");
  sendPlainPayload("Downloading from " + String(downloadUrl.c_str()));

  // Begin OTA update
  HTTPClient otaHttp;
  otaHttp.begin(downloadUrl);
  int otaCode = otaHttp.GET();

  if (otaCode != 200) {
    sendPlainPayload("OTA download failed");
    Serial.printf("OTA download failed. HTTP code: %d\n", otaCode);
    otaHttp.end();
    return;
  }

  int contentLength = otaHttp.getSize();
  if (contentLength <= 0) {
    sendPlainPayload("Invalid content length");
    Serial.println("Invalid content length.");
    otaHttp.end();
    return;
  }

  WiFiClient *stream = otaHttp.getStreamPtr();
  Serial.printf("Free heap before update: %d bytes\n", ESP.getFreeHeap());

  if (!Update.begin(contentLength)) {
    Serial.printf("Update.begin failed. Error: %d\n", Update.getError());
    Update.printError(Serial);
    otaHttp.end();
    return;
  }

  size_t written = Update.writeStream(*stream);
  Serial.printf("Written %d / %d bytes\n", written, contentLength);

  if (written == contentLength && Update.end(true)) {
      sendPlainPayload("OTA update successful! Rebooting");
      Serial.println("OTA update successful! Rebooting...");

      // 🛠️ Ensure SPIFFS is mounted again
      if (!SPIFFS.begin(true)) {
        Serial.println("❌ Failed to re-mount SPIFFS before writing version!");
      } else {
        Serial.println("✅ SPIFFS re-mounted before writing version.");
        writeStoredVersion(newVersion);
      }

      // ✅ Confirm it works
      String currentVersion = readStoredVersion();
      currentVersion.trim();
      Serial.println("Re-read version: " + currentVersion);

      delay(3000);
      ESP.restart();
  }
  else {
    sendPlainPayload("OTA update failed");
    Serial.println("OTA update failed!");
    Update.printError(Serial);
    if (!Update.end()) {
      Serial.printf("Update.end failed. Error: %d\n", Update.getError());
      Update.printError(Serial);
    }
  }

  otaHttp.end();
}

void setupModel() {
    Serial.println("Loading model...");
    model = tflite::GetModel(model_data);
    if (model->version() != TFLITE_SCHEMA_VERSION) {
      sendPlainPayload("Model schema version mismatch!");
      Serial.println("Model schema version mismatch!");
    }
    constexpr int kMaxTensors = 64;

    auto allocator = tflite::MicroAllocator::Create(tensor_arena, kTensorArenaSize);
    interpreter = new tflite::MicroInterpreter(model, resolver, allocator);

    // interpreter = new tflite::MicroInterpreter(model, resolver, tensor_arena, kTensorArenaSize);
    interpreter->AllocateTensors();
    input_tensor = interpreter->input(0);
    output_tensor = interpreter->output(0);

    // Initialize state tensors
    for (int i = 0; i < 1; i++) {
        input_states[i] = interpreter->input(i + 1);
        output_states[i] = interpreter->output(i + 1);

        size_t expected_size = 0;
        bool is_float32 = (i == 6); 

        switch (i) {
            case 0: expected_size = STATE0_SIZE; break;
            // case 1: expected_size = STATE1_SIZE; break;
            // case 2: expected_size = STATE2_SIZE; break;
            // case 3: expected_size = STATE3_SIZE; break;
            // case 4: expected_size = STATE4_SIZE; break;
            // case 5: expected_size = STATE5_SIZE; break;
            // case 6: expected_size = STATE6_SIZE; break;
        }

        size_t actual_elements = input_states[i]->bytes / (is_float32 ? sizeof(float) : sizeof(int8_t));

        if (actual_elements != expected_size) {
            sendPlainPayload("State size mismatch");
            Serial.printf("State %d size mismatch! Expected %d, got %d\n",
                          i, expected_size, actual_elements);
        }

        // Clear the state buffer
        if (is_float32)
            memset(input_states[i]->data.f, 0, input_states[i]->bytes);
        else
            memset(input_states[i]->data.int8, 0, input_states[i]->bytes);
    }
    sendPlainPayload("Model loaded successfully");
    Serial.println("Model loaded successfully.");

}

void applyHannWindow() {
  for (int i = 0; i < WINDOW_SIZE; i++) {
    hannWindow[i] = 0.5f - 0.5f * cosf(2 * PI * i / (WINDOW_SIZE - 1));
  }
}

void setupI2S() {
  i2s_config_t i2s_config = {
    .mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX),
    .sample_rate = SAMPLE_RATE,
    .bits_per_sample = I2S_BITS_PER_SAMPLE_16BIT,
    .channel_format = I2S_CHANNEL_FMT_ONLY_LEFT,
    .communication_format = I2S_COMM_FORMAT_STAND_I2S,
    .intr_alloc_flags = ESP_INTR_FLAG_LEVEL1,
    .dma_buf_count = 4,
    .dma_buf_len = 1024,
    .use_apll = false,
    .tx_desc_auto_clear = false,
    .fixed_mclk = 0
  };

  i2s_pin_config_t pin_config = {
    .bck_io_num = I2S_SCK,
    .ws_io_num = I2S_WS,
    .data_out_num = -1,
    .data_in_num = I2S_SD
  };

  i2s_driver_install(I2S_NUM_0, &i2s_config, 0, NULL);
  i2s_set_pin(I2S_NUM_0, &pin_config);
  i2s_zero_dma_buffer(I2S_NUM_0);
}

void recordAudio() {
  size_t bytesRead;
  i2s_read(I2S_NUM_0, (void*)audioRaw, sizeof(audioRaw), &bytesRead, portMAX_DELAY);

  for (int i = 0; i < WINDOW_SIZE; i++) {
    float normSample = (float)audioRaw[i] / 32768.0f;
    audioFloat[i] = normSample * hannWindow[i];
  }
}

void computeFFT() {
  for (int i = 0; i < FFT_SIZE; i++) {
    if (i < WINDOW_SIZE) {
      vReal[i] = audioFloat[i];
    } else {
      vReal[i] = 0.0f;
    }
    vImag[i] = 0.0f;
  }
  FFT.compute(vReal, vImag, FFT_SIZE, FFT_FORWARD);
  FFT.complexToMagnitude(vReal, vImag, FFT_SIZE);
}

float hzToMel(float hz) {
  return 2595.0f * log10f(1.0f + hz / 700.0f);
}

float melToHz(float mel) {
  return 700.0f * (powf(10.0f, mel / 2595.0f) - 1.0f);
}

void computeMelFilterbank() {
  float melMin = hzToMel(0);
  float melMax = hzToMel(SAMPLE_RATE / 2);
  float melPoints[MEL_BINS + 2];
  int binEdges[MEL_BINS + 2];

  for (int i = 0; i < MEL_BINS + 2; i++) {
    melPoints[i] = melToHz(melMin + (melMax - melMin) * i / (MEL_BINS + 1));
    binEdges[i] = floor((FFT_SIZE + 1) * melPoints[i] / SAMPLE_RATE);
  }

  for (int m = 0; m < MEL_BINS; m++) {
    melEnergies[m] = 0.0f;

    for (int k = binEdges[m]; k < binEdges[m + 1]; k++) {
      float weight = (float)(k - binEdges[m]) / (binEdges[m + 1] - binEdges[m]);
      melEnergies[m] += vReal[k] * weight;
    }

    for (int k = binEdges[m + 1]; k < binEdges[m + 2]; k++) {
      float weight = (float)(binEdges[m + 2] - k) / (binEdges[m + 2] - binEdges[m + 1]);
      melEnergies[m] += vReal[k] * weight;
    }

    melEnergies[m] = log10f(melEnergies[m] + 1e-6f);  // Log scaling
  }
}

void computeDCT() {
  for (int k = 0; k < MFCC_COUNT; k++) {
    float sum = 0.0f;
    for (int n = 0; n < MEL_BINS; n++) {
      sum += melEnergies[n] * cosf(PI * k * (2.0f * n + 1) / (2.0f * MEL_BINS));
    }
    mfccs[k] = sum;
  }
}

bool connectWiFi() {
  if (strlen(ssid) == 0 || strlen(password) == 0) {
    Serial.println("No SSID or password provided.");
    return false;
  }

  WiFi.begin(ssid, password);
  Serial.println("Attempting WiFi connection...");

  unsigned long startAttemptTime = millis();
  const unsigned long wifiTimeout = 10000;

  while (WiFi.status() != WL_CONNECTED && millis() - startAttemptTime < wifiTimeout) {
    delay(500);
    Serial.print(".");
  }

  if (WiFi.status() == WL_CONNECTED) {
    Serial.println("\nWiFi connected.");
    return true;
  } else {
    Serial.println("\nFailed to connect to WiFi.");
    return false;
  }
}

void setup() {
  Serial.begin(115200);
  bool wifiConnected = connectWiFi();

  if (wifiConnected) {
    bool connected = client.connect("ws://192.168.1.4:8000");
    if (!connected) {
      Serial.println("WebSocket connection failed!");
    } else {
      Serial.println("WebSocket connected!");
    }
  } else {
    Serial.println("Skipping WebSocket because WiFi is not connected.");
  }


  setupModel();
  setupI2S();
  applyHannWindow();
}

void loop() {
  recordAudio();
  computeFFT();
  computeMelFilterbank();
  computeDCT();

  input_tensor = interpreter->input(0);

  for (int i = 0; i < MFCC_COUNT; i++) {
      float value = mfccs[i];
      float scale = input_tensor->params.scale;
      int zero_point = input_tensor->params.zero_point;
      int8_t quantized = (int8_t)(round(value / scale) + zero_point);
      quantized = max((int8_t)-128, min((int8_t)127, quantized));
      input_tensor->data.int8[i] = quantized;

  }

  unsigned long start_time = millis();  // Start timing

  if (interpreter->Invoke() != kTfLiteOk) {
      Serial.println("Inference failed!");
      return;
  }

  unsigned long end_time = millis();  // End timing
  unsigned long inference_time = end_time - start_time;

  output_tensor = interpreter->output(0);
  int8_t max_score = -128;
  int predicted_index = -1;

  for (int i = 0; i < output_tensor->dims->data[1]; i++) {
      int8_t score = output_tensor->data.int8[i];
      if (score > max_score) {
          max_score = score;
          predicted_index = i;
      }
  }

  if (predicted_index >= 0 && predicted_index < numLabels && max_score >= 80) {
      Serial.print("Detected v1: ");
      Serial.print(labels[predicted_index]);
      Serial.print(" (Score: ");
      Serial.print(max_score);
      Serial.print(") Inference time: ");
      Serial.println(inference_time);
      sendPlainPayload("Predicted label: " + String(labels[predicted_index]) +
                        " | Score: " + String(max_score) +
                        " | Inference Time: " + String(inference_time) + "ms");
  }

  for (int i = 0; i < 1; i++) {
      TfLiteTensor* in_state = interpreter->input(i + 1);
      TfLiteTensor* out_state = interpreter->output(i + 1);

      // Case 1: output is int8, input expects float32 → cast each value
      if (in_state->type == kTfLiteFloat32 && out_state->type == kTfLiteInt8) {
          int count = in_state->bytes / sizeof(float);
          float scale = out_state->params.scale;
          int zero_point = out_state->params.zero_point;
          for (int j = 0; j < count; j++) {
              in_state->data.f[j] = (static_cast<float>(out_state->data.int8[j]) - zero_point) * scale;
          }
          continue;
      }

      // Case 2: both are int8 → direct memory copy
      if (in_state->type == kTfLiteInt8 && out_state->type == kTfLiteInt8) {
          memcpy(in_state->data.int8, out_state->data.int8, in_state->bytes);
          continue;
      }

      // Case 3: both are float32 → direct memory copy
      if (in_state->type == kTfLiteFloat32 && out_state->type == kTfLiteFloat32) {
          memcpy(in_state->data.f, out_state->data.f, in_state->bytes);
          continue;
      }

      // Unsupported type combination
      Serial.printf("Unsupported state type combination at index %d: input type=%d, output type=%d\n",
                    i, in_state->type, out_state->type);
  }

  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("WiFi disconnected. Attempting reconnection...");
    bool wifiConnected = connectWiFi();

    if (wifiConnected) {
      bool connected = client.connect("ws://192.168.1.4:8000");
      if (!connected) {
        Serial.println("WebSocket reconnection failed!");
      } else {
        Serial.println("WebSocket reconnected!");
      }
    }
  }
  else{
    checkForOTAUpdate();
  }

}

