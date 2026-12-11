#pragma once

// SlotStore on the ESP32's flash (LittleFS). One file per slot, /s/<key in hex>.bin, plus
// /meta.bin for tombstones, user deletion counters, and the session counter.
// Every write goes to a temp file first and is then renamed, so a power cut mid-write
// leaves the old copy intact.

#include <LittleFS.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "src/meshstate/replica.h"
#include "src/meshstate/rounds.h"

// Whole-file read; 0 if missing, too big, or short.
inline size_t flash_read_file(const char* path, uint8_t* out, size_t capacity) {
    if (!LittleFS.exists(path)) {
        return 0;
    }
    File file = LittleFS.open(path, "r");
    if (!file) {
        return 0;
    }
    size_t size = file.size();
    size_t length = size <= capacity ? file.read(out, size) : 0;
    file.close();
    return length == size ? length : 0;
}

// Write to `temp`, then rename over `path`: a power cut leaves the old copy or the new one.
inline bool flash_write_file(const char* temp, const char* path, const uint8_t* data, size_t length) {
    File file = LittleFS.open(temp, "w");
    if (!file) {
        return false;
    }
    size_t written = file.write(data, length);
    file.close();
    if (written != length) {
        return false;
    }
    LittleFS.remove(path);
    return LittleFS.rename(temp, path);
}

class FlashStore : public meshstate::SlotStore {
public:
    bool begin() {
        if (!LittleFS.begin(true)) {  // true: format on first use
            return false;
        }
        if (!LittleFS.exists("/s")) {
            LittleFS.mkdir("/s");
        }
        return true;
    }

    int list(uint32_t* keys, int capacity) override {
        int count = 0;
        File dir = LittleFS.open("/s");
        if (!dir) {
            return 0;
        }
        File file = dir.openNextFile();
        while (file && count < capacity) {
            const char* name = file.name();  // "0102000a.bin"
            const char* slash = std::strrchr(name, '/');
            if (slash != nullptr) {
                name = slash + 1;
            }
            // ".tmp" too: a crash between writing and renaming leaves only the temp file.
            if (std::strlen(name) == 12 && (std::strcmp(name + 8, ".bin") == 0 || std::strcmp(name + 8, ".tmp") == 0)) {
                uint32_t key = uint32_t(std::strtoul(name, nullptr, 16));
                bool seen = false;
                for (int i = 0; i < count; i++) {
                    seen = seen || keys[i] == key;
                }
                if (!seen) {
                    keys[count++] = key;
                }
            }
            file.close();
            file = dir.openNextFile();
        }
        return count;
    }

    size_t load(uint32_t key, uint8_t* out, size_t capacity) override {
        char path[24];
        slot_path(path, sizeof(path), key, false);
        size_t length = read_file(path, out, capacity);
        if (length == 0) {
            slot_path(path, sizeof(path), key, true);
            length = read_file(path, out, capacity);
        }
        return length;
    }

    bool save(uint32_t key, const uint8_t* data, size_t length) override {
        char path[24];
        char temp[24];
        slot_path(path, sizeof(path), key, false);
        slot_path(temp, sizeof(temp), key, true);
        return write_file(temp, path, data, length);
    }

    bool erase(uint32_t key) override {
        char path[24];
        slot_path(path, sizeof(path), key, false);
        if (LittleFS.exists(path)) {
            LittleFS.remove(path);
        }
        slot_path(path, sizeof(path), key, true);
        if (LittleFS.exists(path)) {
            LittleFS.remove(path);
        }
        return true;
    }

    size_t load_meta(uint8_t* out, size_t capacity) override {
        size_t length = read_file("/meta.bin", out, capacity);
        if (length == 0) {
            length = read_file("/meta.tmp", out, capacity);  // crash between write and rename
        }
        return length;
    }

    bool save_meta(const uint8_t* data, size_t length) override {
        return write_file("/meta.tmp", "/meta.bin", data, length);
    }

private:
    static void slot_path(char* out, size_t size, uint32_t key, bool temporary) {
        std::snprintf(out, size, "/s/%08lx.%s", (unsigned long)key, temporary ? "tmp" : "bin");
    }

    static size_t read_file(const char* path, uint8_t* out, size_t capacity) {
        return flash_read_file(path, out, capacity);
    }

    static bool write_file(const char* temp, const char* path, const uint8_t* data, size_t length) {
        return flash_write_file(temp, path, data, length);
    }
};

// The pointer model's Raft state, current model and pending model: /r0.bin, /r1.bin, /r2.bin.
class FlashRoundStore : public meshstate::RoundStore {
public:
    size_t load(int which, uint8_t* out, size_t capacity) override {
        char path[12];
        std::snprintf(path, sizeof(path), "/r%d.bin", which);
        size_t length = flash_read_file(path, out, capacity);
        if (length == 0) {
            std::snprintf(path, sizeof(path), "/r%d.tmp", which);  // crash between write and rename
            length = flash_read_file(path, out, capacity);
        }
        return length;
    }
    bool save(int which, const uint8_t* data, size_t length) override {
        char path[12];
        char temp[12];
        std::snprintf(path, sizeof(path), "/r%d.bin", which);
        std::snprintf(temp, sizeof(temp), "/r%d.tmp", which);
        return flash_write_file(temp, path, data, length);
    }
};

// Raw pointer samples recorded at this hub (they never leave it): fixed 32-byte records in
// /ps.bin. Appends go straight to the file; deleting a person rewrites it without them.
class FlashSampleStore : public meshstate::SampleStore {
public:
    void begin() {
        if (LittleFS.exists("/ps.tmp") && !LittleFS.exists("/ps.bin")) {
            LittleFS.rename("/ps.tmp", "/ps.bin");  // crash during a rewrite
        }
        File file = LittleFS.open("/ps.bin", "r");
        count_ = file ? int(file.size() / RECORD) : 0;
        if (file) {
            file.close();
        }
    }
    int count() override { return count_; }
    bool read(int index, meshstate::PointerSample& out) override {
        if (index < 0 || index >= count_) {
            return false;
        }
        if (!reader_) {
            reader_ = LittleFS.open("/ps.bin", "r");
            if (!reader_) {
                return false;
            }
        }
        if (!reader_.seek(size_t(index) * RECORD)) {
            return false;
        }
        return reader_.read(reinterpret_cast<uint8_t*>(&out), RECORD) == RECORD;
    }
    bool append(const meshstate::PointerSample& sample) override {
        if (count_ >= meshstate::MAX_POINTER_SAMPLES) {
            return false;
        }
        close_reader();
        File file = LittleFS.open("/ps.bin", "a");
        if (!file) {
            return false;
        }
        bool ok = file.write(reinterpret_cast<const uint8_t*>(&sample), RECORD) == RECORD;
        file.close();
        if (ok) {
            count_++;
        }
        return ok;
    }
    int remove_if(bool (*dead)(void*, const meshstate::PointerSample&), void* context) override {
        close_reader();
        File in = LittleFS.open("/ps.bin", "r");
        if (!in) {
            return 0;
        }
        File out = LittleFS.open("/ps.tmp", "w");
        if (!out) {
            in.close();
            return 0;
        }
        int kept = 0;
        int removed = 0;
        meshstate::PointerSample sample;
        while (in.read(reinterpret_cast<uint8_t*>(&sample), RECORD) == RECORD) {
            if (dead(context, sample)) {
                removed++;
            } else if (out.write(reinterpret_cast<const uint8_t*>(&sample), RECORD) == RECORD) {
                kept++;
            }
        }
        in.close();
        out.close();
        if (removed == 0) {
            LittleFS.remove("/ps.tmp");
            return 0;
        }
        LittleFS.remove("/ps.bin");
        LittleFS.rename("/ps.tmp", "/ps.bin");
        count_ = kept;
        return removed;
    }

private:
    static constexpr size_t RECORD = sizeof(meshstate::PointerSample);
    static_assert(sizeof(meshstate::PointerSample) == 32, "sample records are 32 bytes on flash");
    void close_reader() {
        if (reader_) {
            reader_.close();
        }
    }
    File reader_;
    int count_ = 0;
};
