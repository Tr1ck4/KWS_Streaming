#include <Arduino.h>
#include <driver/i2s.h>
#include <arduinoFFT.h>
#include <ArduTFLite.h>
#include <WiFi.h>
#include <HTTPClient.h>
#include <SPIFFS.h>
#include <ArduinoJson.h>


#include "int8_data.h"

#define SAMPLE_RATE     16000
#define FFT_SIZE        1024
#define WINDOW_SIZE     640        // 40ms
#define WINDOW_STRIDE   320        // 20ms
#define MEL_BINS        20
#define MFCC_COUNT      13

#define I2S_WS          25
#define I2S_SD          33
#define I2S_SCK         32

const char* ssid = "";
const char* password = "";
const char* serverBaseUrl = ""; //your server goes here
String serverUrl = String(serverBaseUrl) + "/log";
String currentURL = String(serverBaseUrl) + "/current";
String OTA_UPDATE_URL = String(serverBaseUrl) + "/update";
const char* versionFilePath = "/version.txt";
const char* modelPath = "/model.tflite";

float hannWindow[WINDOW_SIZE];
float audioFloat[WINDOW_SIZE];
int16_t audioRaw[WINDOW_SIZE];

// FFT buffers
float vReal[FFT_SIZE];
float vImag[FFT_SIZE];

// Mel & MFCC
float melEnergies[MEL_BINS];
float mfccs[MFCC_COUNT];

#define NUM_FRAMES 49

static int8_t mockData[1][49][13] = {0};
int8_t mfccBuffer[NUM_FRAMES][MFCC_COUNT] = {0};  // For feeding into the model
int frameIndex = 0;

ArduinoFFT<float> FFT = ArduinoFFT<float>(vReal, vImag, FFT_SIZE, SAMPLE_RATE);

const char* labels[] = {"_silence_", "_unknown_", "yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"};
const int numLabels = sizeof(labels) / sizeof(labels[0]);


// TensorFlow Lite globals
constexpr int kTensorArenaSize = 24 * 1024;  // Increased for internal state
alignas(16) uint8_t tensor_arena[kTensorArenaSize];
const tflite::Model* model = nullptr;
uint8_t* modelBuffer = nullptr;  // Make it global to persist after function exits
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;

String getDeviceId() {
  uint64_t chipid = ESP.getEfuseMac(); // Get unique 64-bit ID
  char id[17];
  snprintf(id, sizeof(id), "%04X%08X", (uint16_t)(chipid>>32), (uint32_t)chipid);
  return String(id);
}

void checkAndUpdateModel() {
  String currentVersion = readStoredVersion();
  currentVersion.trim();
  String url = serverBaseUrl + String("/current?version=") + currentVersion;
  HTTPClient http;
  url.trim();             // fix it in place
  http.begin(url);        // then use the trimmed url

  int httpCode = http.GET();
  Serial.println(url);

  if (httpCode != 200) {
    Serial.printf("Failed to check update, HTTP code: %d\n", httpCode);
    http.end();
    return;
  }

  String payload = http.getString();
  http.end();

  DynamicJsonDocument doc(1024);
  deserializeJson(doc, payload);

  bool update = doc["update"];
  if (!update) {
    Serial.println("Model is up to date.");
    return;
  }

  String version = doc["version"];
  String filename = doc["filename"];
  String downloadUrl = serverBaseUrl + String("/model/") + filename;

  Serial.printf("New model found: %s (version %s)\n", filename.c_str(), version.c_str());

  // Download model
  if (!downloadModel(downloadUrl.c_str(), modelPath)) {
    Serial.println("Model download failed.");
    return;
  }

  // Save version info
  writeStoredVersion(version, filename);

  loadModelFromSPIFFS(modelPath);
  setupModel();
}

bool downloadModel(const char* url, const char* destPath) {
  HTTPClient http;
  http.begin(url);
  int httpCode = http.GET();

  if (httpCode != 200) {
    Serial.printf("Failed to download model: HTTP %d\n", httpCode);
    http.end();
    return false;
  }

  WiFiClient* stream = http.getStreamPtr();
  File file = SPIFFS.open(destPath, "w");

  if (!file) {
    Serial.println("Failed to open file for writing");
    http.end();
    return false;
  }

  int bytes = 0;
  uint8_t buff[128];
  while (http.connected() && stream->available()) {
    size_t len = stream->readBytes(buff, sizeof(buff));
    file.write(buff, len);
    bytes += len;
  }

  file.close();
  http.end();
  Serial.printf("Model downloaded: %d bytes\n", bytes);
  return true;
}

String readStoredVersion() {
  if (!SPIFFS.exists(versionFilePath)) return "0.0";

  File file = SPIFFS.open(versionFilePath, "r");
  if (!file) return "";

  String line = file.readStringUntil('\n'); // first line = version
  file.close();
  return line;
}

void writeStoredVersion(const String& version, const String& filename) {
  File file = SPIFFS.open(versionFilePath, "w");
  if (!file) {
    Serial.println("Failed to write version file");
    return;
  }

  file.println(version);
  file.println(filename);
  file.close();
}

void loadModelFromSPIFFS(const String& modelFilename) {
    if (!SPIFFS.begin(true)) {
        Serial.println("Failed to mount SPIFFS");
        return;
    }

    File modelFile = SPIFFS.open(modelFilename, "r");
    if (!modelFile || modelFile.isDirectory()) {
        Serial.println("Failed to open model file: " + modelFilename);
        return;
    }

    size_t modelSize = modelFile.size();
    Serial.printf("Model size: %d bytes\n", modelSize);

    uint8_t* modelBuffer = (uint8_t*)malloc(modelSize);
    if (!modelBuffer) {
        Serial.println("Failed to allocate memory for model");
        modelFile.close();
        return;
    }

    modelFile.read(modelBuffer, modelSize);
    modelFile.close();

    model = tflite::GetModel(modelBuffer);
    if (model == nullptr || model->version() != TFLITE_SCHEMA_VERSION) {
        Serial.println("Failed to parse or schema mismatch");
        free(modelBuffer);
        return;
    }

    Serial.println("Model loaded from SPIFFS successfully!");
}

void setupModel() {
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        Serial.println("Model schema version mismatch!");
        return;
    }
    static tflite::AllOpsResolver resolver;

    interpreter = new tflite::MicroInterpreter(model, resolver, tensor_arena, kTensorArenaSize );

    // Allocate tensors
    TfLiteStatus allocate_status = interpreter->AllocateTensors();
    if (allocate_status != kTfLiteOk) {
        Serial.println("AllocateTensors() failed - possible causes:");
        Serial.println("- Insufficient arena memory (try increasing kTensorArenaSize)");
        Serial.println("- Missing ops in resolver");
        
        return;
    }

    // Serial.println(interpreter->GetErrorReporter()->buffer());
    Serial.printf("Arena used: %d/%d bytes\n", 
                     interpreter->arena_used_bytes(), kTensorArenaSize);

    // Verify tensors
    input = interpreter->input(0);
    output = interpreter->output(0);

    Serial.print("Input tensor shape: [");
    for (int i = 0; i < input->dims->size; ++i) {
        Serial.print(input->dims->data[i]);
        if (i < input->dims->size - 1) Serial.print(", ");
    }
    Serial.println("]");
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
  FFT.windowing(vReal, FFT_SIZE, FFT_WIN_TYP_RECTANGLE, FFT_FORWARD);  // Already applied Hann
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

void printMFCCs() {
  Serial.print("MFCCs: ");
  for (int i = 0; i < MFCC_COUNT; i++) {
    Serial.print(mfccs[i], 4);
    Serial.print(" ");
  }
  Serial.println();
}

void printTensorDetails(const char* name, TfLiteTensor* tensor) {
    Serial.printf("%s tensor dimensions: [", name);
    for (int i = 0; i < tensor->dims->size; i++) {
        Serial.printf("%d", tensor->dims->data[i]);
        if (i < tensor->dims->size - 1) Serial.print(", ");
    }
    Serial.println("]");
}

void setup() {
  Serial.begin(115200);
  WiFi.begin(ssid, password);
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }

  if (!SPIFFS.begin(true)) {
    Serial.println("Failed to mount SPIFFS");
    return;
  }
  loadModelFromSPIFFS(modelPath);

  checkAndUpdateModel();

  setupI2S();

  applyHannWindow();

}

void loop(){

    recordAudio();
    computeFFT();
    computeMelFilterbank();
    computeDCT();

    // Shift MFCC buffer left (drop oldest frame)
    for (int i = 0; i < NUM_FRAMES - 1; i++) {
        memcpy(mfccBuffer[i], mfccBuffer[i + 1], sizeof(int8_t) * MFCC_COUNT);
    }

    // Quantize the new MFCCs to int8 and store at the end
    for (int i = 0; i < MFCC_COUNT; i++) {
        float value = mfccs[i];
        // Clamp and quantize: adjust these scale/zeroPoint based on training values
        float scale = input->params.scale;         // e.g., 0.1
        int zero_point = input->params.zero_point; // e.g., -128
        int8_t quantized = (int8_t)(round(value / scale) + zero_point);
        quantized = max((int8_t)-128, min((int8_t)127, quantized)); // clip to int8 range
        mfccBuffer[NUM_FRAMES - 1][i] = quantized;
    }

    Serial.println(input->params.scale);
    Serial.println(input->params.zero_point);

    Serial.print("MFCCs: ");
    for (int i = 0; i < MFCC_COUNT; i++) {
      Serial.print(mfccs[i]);
      Serial.print(" ");
    }
    Serial.println();

    Serial.print("MFCCs: ");
    for (int i = 0; i < MFCC_COUNT; i++) {
      Serial.print(mfccBuffer[48][i], 4);
      Serial.print(" ");
    }
    Serial.println();

    memcpy(input->data.int8, mfccBuffer, sizeof(mfccBuffer));


    // Run inference
    if (interpreter->Invoke() != kTfLiteOk) {
      Serial.println("Inference failed!");
      return;
    }

    int8_t max_score = -128;
    int predicted_index = -1;

    for (int i = 0; i < output->dims->data[1]; i++) {
        int8_t score = output->data.int8[i];
        if (score > max_score) {
            max_score = score;
            predicted_index = i;
        }
    }

    // Output label
    if (predicted_index >= 0 && predicted_index < numLabels) {
        Serial.print("Predicted label: ");
        Serial.print(labels[predicted_index]);
        Serial.print(" (score: ");
        Serial.print(max_score);
        Serial.println(")");
    } else {
        Serial.println("Prediction out of bounds!");
    }

    if (WiFi.status() == WL_CONNECTED) {
        HTTPClient http;
        http.begin(serverUrl);
        http.addHeader("Content-Type", "application/json");

        String payload = "{";
        payload += "\"deviceId\":\"" + getDeviceId() + "\",";
        payload += "\"message\":\"Predicted label: " + String(labels[predicted_index]) + " (score: " + String(max_score) + ")\"";
        payload += "}";

        int httpResponseCode = http.POST(payload);

        if (httpResponseCode > 0) {
            String response = http.getString();
            Serial.println("Server response: " + response);
        } else {
            Serial.printf("Failed to send log. HTTP error: %d\n", httpResponseCode);
        }

        http.end();
    } else {
        Serial.println("WiFi not connected. Cannot send log.");
    }
    checkAndUpdateModel();
    delay(100);
}

