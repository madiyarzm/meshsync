#pragma once

// Change this for each board: 'A', 'B', 'C', ... up to 'H'.
constexpr char BOARD_LETTER = 'A';

#include <cstdint>

#include "src/meshstate/meshstate.h"

constexpr int DEVICE_ID = BOARD_LETTER - 'A';  // this board's id in slot keys
static_assert(DEVICE_ID >= 0 && DEVICE_ID < meshstate::MAX_DEVICES, "BOARD_LETTER must be A-H");

// Which app this board runs. Boards only sync with boards running the same app.
#define APP_DIGITS 1  // Wi-Fi drawing page (the digits-v1 demo)
#define APP_FACE 2    // webcam gestures + gaze, browser page over USB serial
#ifndef APP_MODE  // a build flag may choose (-DAPP_MODE=1 builds the digit demo)
#define APP_MODE APP_FACE
#endif

// Face mode: run the mesh side (radio, sync, flash saves) on core 0, so live predictions on
// core 1 don't wait for it. false = everything in loop(), to measure the difference.
constexpr bool SYNC_ON_CORE0 = true;
// Face mode: boards that take part in the pointer model's training rounds (Raft + FedAvg).
// Bit 0 = A. Every member must be within radio range of the others; a majority must be on.
constexpr uint8_t RAFT_MEMBERS = 0b00000111;  // A, B, C

// Face mode: 1 = this hub is also a Bluetooth mouse (the app's --output ble sends MOUSE lines),
// so it can control a computer or iPad with nothing installed. Bluetooth shares the radio with
// ESP-NOW, so mesh sync gets slower. Needs a bigger app partition: in the Arduino IDE pick
// Tools > Partition Scheme > "Huge APP"; PlatformIO: pio run -e esp32ble.
#ifdef BLE_MOUSE_BUILD
#define BLE_MOUSE 1  // pio run -e esp32ble
#else
#define BLE_MOUSE 0
#endif
constexpr uint32_t MESH_TASK_STACK = 8192;
constexpr size_t SERIAL_TX_BUFFER = 4096;

constexpr uint8_t WIFI_CHANNEL = 1;           // ESP-NOW and the access point must share one channel
constexpr const char* WIFI_NAME_PREFIX = "Madiyar-Hub";  // board A shows up as "Madiyar-Hub-A"
constexpr const char* AP_PASSWORD = nullptr;  // open network for visitors; or 8+ characters to lock it
constexpr int AP_MAX_CLIENTS = 8;
constexpr int LED_PIN = 2;

// Open sessions are saved this often. Only saved versions are ever sent to other boards.
constexpr uint32_t SAVE_INTERVAL_MS = 2000;
