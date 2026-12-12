// Laptop simulator for the sync protocol: many virtual hubs in one process, connected by a
// fake radio that drops, delays, reorders, duplicates, and corrupts packets, with switchable
// partitions. All randomness comes from one seed, so any run (and any failure) can be replayed.
//
//   .pio/build/native/program                 one verbose run (seed 1, 6 hubs)
//   .pio/build/native/program 42 8            one verbose run with seed 42 and 8 hubs
//   .pio/build/native/program --seeds 500     automated test: convergence + no resurrection
//   .pio/build/native/program --capacity 50   more people than MAX_SLOTS: refusals, no corruption
//   .pio/build/native/program --hops 50       relays in a line: time per hop, broadcast savings
//   .pio/build/native/program --raft 50       pointer model: Raft-coordinated FedAvg, partitions, deletion
//   .pio/build/native/program --hub [hubs]    a hub for the desktop app (app/): the USB text protocol on
//                                             stdin/stdout, hub A of a line of simulated hubs, real time
//
// Exit code 1 if any check fails.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "models.h"
#include "replica.h"
#include "rounds.h"
#include "sync.h"

using namespace meshstate;

namespace sim {

// Small deterministic random generator (xorshift64*). Same numbers on every machine.
class Random {
public:
    void seed(uint64_t value) { state_ = value * 2654435761u + 1; }
    uint32_t next() {
        state_ ^= state_ >> 12;
        state_ ^= state_ << 25;
        state_ ^= state_ >> 27;
        return uint32_t((state_ * 2685821657736338717ull) >> 32);
    }
    uint32_t below(uint32_t limit) { return limit == 0 ? 0 : next() % limit; }
    bool chance(double probability) { return next() < probability * 4294967296.0; }

private:
    uint64_t state_ = 1;
};

struct FaultConfig {
    double drop_rate;       // packet never arrives
    double duplicate_rate;  // packet arrives twice
    double corrupt_rate;    // one random byte is flipped
    uint32_t min_delay_ms;  // random delay per packet; different delays reorder packets
    uint32_t max_delay_ms;
};

struct RadioStats {
    uint32_t sent;  // one per receiver, since a broadcast reaches each hub separately
    uint32_t delivered;
    uint32_t dropped;
    uint32_t blocked;  // no link between the two hubs right now
    uint32_t duplicated;
    uint32_t corrupted;
    uint32_t overflowed;  // in-flight queue full (should stay 0)
};

constexpr uint8_t SIM_APP = 2;
constexpr uint32_t FLUSH_INTERVAL_MS = 2000;  // same as the firmware: save open sessions every 2 s
constexpr int MAX_TRACKED_USERS = 256;

class World {
public:
    static constexpr uint32_t STEP_MS = 5;

    // rounds = also run the pointer model's Raft/FedAvg engine on every hub (all are members).
    bool reset(uint64_t seed, int num_hubs, const FaultConfig& faults, bool rounds = false);

    // Who can hear whom. set_groups: hubs hear their own group. set_line: only neighbors.
    void set_groups(const int group_of_hub[]);
    void set_line();
    void heal();
    void set_link(int a, int b, bool on);
    bool link(int a, int b) const { return link_[a][b]; }
    void set_faults(const FaultConfig& faults) { faults_ = faults; }
    void reboot(int hub);  // power cut: unsaved samples are lost, saved state reloads
    void advance(uint32_t duration_ms);

    // People calibrating: one random sample for whoever sits at this hub (a new user if nobody).
    void teach_random(int hub);
    // If a person's data is deleted while they sit at a hub, seat a new person right away
    // (keeps the automated runs busy). The playground turns this off.
    bool reseat_after_delete = true;
    void finish_user(int hub);  // that person leaves; their sessions are closed (saved)
    void finish_everyone();
    uint16_t user_at(int hub) const { return calibration_[hub].active ? calibration_[hub].user : 0; }
    uint16_t last_user_at(int hub) const { return calibration_[hub].user; }

    // Deletions, recorded in the world's own ground truth (not trusted from the hubs).
    bool delete_random_slot(int hub);
    void delete_user(int hub, uint16_t user);

    bool converged();
    // Number of slots, on any hub, that the ground truth says must be gone.
    int resurrected_slots();
    // Number of (hub, slot) pairs missing although nobody deleted the slot: wrongly lost data.
    int wrongly_lost_slots();
    bool totals_consistent();  // every hub's running totals equal a fresh recount

    uint32_t now_ms() const { return now_ms_; }
    Random& random() { return random_; }
    const RadioStats& radio_stats() const { return radio_; }
    Replica& replica(int hub) { return replicas_[hub]; }
    const SyncEngine& engine(int hub) const { return engines_[hub]; }
    RoundEngine& rounds(int hub) { return rounds_[hub]; }
    SampleStore& samples(int hub) { return samples_[hub]; }
    bool rounds_enabled() const { return rounds_enabled_; }
    // Raft safety, checked from outside the hubs: two leaders in one term, or two hubs applying
    // different entries at the same log index.
    int raft_violations() const { return raft_violations_; }
    uint32_t raft_applied_max() const { return applied_max_; }
    int num_hubs() const { return num_hubs_; }
    uint16_t users_created() const { return uint16_t(next_user_ - 1); }

    // For the visual playground: packets in the air, and recent sync events.
    struct PacketView {
        uint8_t from;
        uint8_t to;
        uint8_t type;
        uint32_t sent_ms;
        uint32_t deliver_ms;
    };
    int packets_in_flight(PacketView* out, int capacity) const;
    struct EventView {
        uint32_t time_ms;
        uint8_t hub;
        uint8_t kind;  // SyncEvent
        uint32_t id;
    };
    static constexpr int EVENT_LOG = 64;
    int event_count() const { return event_count_; }
    const EventView& event(int i) const { return events_[(event_count_ - 1 - i) % EVENT_LOG]; }  // 0 = newest

    // For the face page's simulated hub: sees every packet a hub sends (to = -1) and every
    // packet that arrives (the mesh monitor on a real board hears the same).
    using PacketObserver = void (*)(void* context, int from, int to, const uint8_t* data, size_t length);
    void set_observer(PacketObserver observer, void* context) {
        observer_ = observer;
        observer_context_ = context;
    }

private:
    struct InFlight {
        bool used;
        uint8_t to;
        uint8_t from;
        uint8_t length;
        uint32_t sent_at_ms;
        uint32_t deliver_at_ms;
        uint8_t data[MAX_PACKET_BYTES];
    };
    struct HubContext {
        World* world;
        int hub;
    };
    struct Calibration {
        bool active;
        uint16_t user;
        SlotKey gesture;
        SlotKey gaze;
    };
    static constexpr int MAX_IN_FLIGHT = 8192;

    static void send_from_hub(void* context, const uint8_t* data, size_t length);
    static void on_round_commit(void* context, int device, uint32_t index, const LogEntry& entry);
    static void on_round_leader(void* context, int device, uint32_t term);
    static void on_event(void* context, SyncEvent event, uint32_t id);
    void broadcast(int from, const uint8_t* data, size_t length);
    void queue_packet(int from, int to, const uint8_t* data, size_t length);
    void deliver_due_packets();
    bool truly_dead(const SlotHeader& header) const;

    int num_hubs_ = 0;
    uint32_t now_ms_ = 0;
    uint32_t last_flush_ms_ = 0;
    uint16_t next_user_ = 1;
    FaultConfig faults_ = {};
    Random random_;
    RadioStats radio_ = {};
    bool link_[MAX_DEVICES][MAX_DEVICES] = {};
    Calibration calibration_[MAX_DEVICES] = {};

    // Ground truth of every deletion anyone ever made.
    uint32_t deleted_keys_[MAX_TOMBSTONES] = {};
    int deleted_key_count_ = 0;
    uint32_t deleted_epoch_[MAX_TRACKED_USERS] = {};
    // Ground truth of every slot that ever got a sample, with its user and creation counter.
    static constexpr int MAX_CREATED = 512;
    SlotHeader created_[MAX_CREATED] = {};
    int created_count_ = 0;
    void record_created(const Replica& replica, SlotKey key);

    EventView events_[EVENT_LOG] = {};
    int event_count_ = 0;
    PacketObserver observer_ = nullptr;
    void* observer_context_ = nullptr;

    MemoryStore<MAX_SLOTS> stores_[MAX_DEVICES];
    Replica replicas_[MAX_DEVICES];
    SyncEngine engines_[MAX_DEVICES];

    bool rounds_enabled_ = false;
    RoundEngine rounds_[MAX_DEVICES];
    MemorySampleStore<MAX_POINTER_SAMPLES> samples_[MAX_DEVICES];  // "flash": survives reboots
    MemoryRoundStore<ROUND_STORE_BYTES> round_stores_[MAX_DEVICES];
    static constexpr int MAX_CHECKED = 8192;
    uint32_t applied_hash_[MAX_CHECKED] = {};  // 0 = nobody applied this index yet
    int8_t leader_of_term_[MAX_CHECKED] = {};  // -1 = none yet
    int raft_violations_ = 0;
    uint32_t applied_max_ = 0;
    void begin_rounds(int hub);
    HubContext contexts_[MAX_DEVICES];
    InFlight in_flight_[MAX_IN_FLIGHT];
};

bool World::reset(uint64_t seed, int num_hubs, const FaultConfig& faults, bool rounds) {
    if (num_hubs < 1 || num_hubs > MAX_DEVICES) {
        return false;
    }
    rounds_enabled_ = rounds;
    raft_violations_ = 0;
    applied_max_ = 0;
    for (int i = 0; i < MAX_CHECKED; i++) {
        applied_hash_[i] = 0;
        leader_of_term_[i] = -1;
    }
    num_hubs_ = num_hubs;
    now_ms_ = 0;
    last_flush_ms_ = 0;
    next_user_ = 1;
    faults_ = faults;
    random_.seed(seed);
    radio_ = {};
    deleted_key_count_ = 0;
    created_count_ = 0;
    event_count_ = 0;
    for (int u = 0; u < MAX_TRACKED_USERS; u++) {
        deleted_epoch_[u] = 0;
    }
    for (int i = 0; i < MAX_IN_FLIGHT; i++) {
        in_flight_[i].used = false;
    }
    for (int hub = 0; hub < num_hubs_; hub++) {
        calibration_[hub] = {};
        stores_[hub].wipe();
        replicas_[hub].begin(uint8_t(hub), &stores_[hub]);
        contexts_[hub] = {this, hub};
        engines_[hub].begin(&replicas_[hub], SIM_APP, &World::send_from_hub, &World::on_event, &contexts_[hub],
                            now_ms_);
        samples_[hub].wipe();
        round_stores_[hub].wipe();
        begin_rounds(hub);
    }
    heal();
    return true;
}

void World::begin_rounds(int hub) {
    if (!rounds_enabled_) {
        return;
    }
    uint8_t members = uint8_t((1u << num_hubs_) - 1u);
    rounds_[hub].begin(uint8_t(hub), members, &replicas_[hub], &samples_[hub], &round_stores_[hub],
                       &World::send_from_hub, &contexts_[hub], now_ms_);
    rounds_[hub].set_observers(&World::on_round_commit, &World::on_round_leader, this);
}

void World::on_round_commit(void* context, int device, uint32_t index, const LogEntry& entry) {
    (void)device;
    World* world = static_cast<World*>(context);
    if (index == 0 || index >= uint32_t(MAX_CHECKED)) {
        return;  // a snapshot jump (its entries were checked when first applied), or beyond the table
    }
    uint8_t bytes[LOG_ENTRY_BYTES];
    uint8_t* p = bytes;
    write_u32(p, entry.term);
    write_u8(p, entry.kind);
    write_u32(p, entry.round);
    write_u32(p, entry.base_crc);
    write_u32(p, entry.model_crc);
    write_u32(p, entry.samples);
    write_u32(p, entry.epoch_sum);
    uint32_t hash = crc32(bytes, sizeof(bytes)) | 1u;  // never 0
    if (world->applied_hash_[index] == 0) {
        world->applied_hash_[index] = hash;
    } else if (world->applied_hash_[index] != hash) {
        world->raft_violations_++;
    }
    if (index > world->applied_max_) {
        world->applied_max_ = index;
    }
}

void World::on_round_leader(void* context, int device, uint32_t term) {
    World* world = static_cast<World*>(context);
    if (term >= uint32_t(MAX_CHECKED)) {
        return;
    }
    if (world->leader_of_term_[term] >= 0 && world->leader_of_term_[term] != device) {
        world->raft_violations_++;
    }
    world->leader_of_term_[term] = int8_t(device);
}

void World::set_link(int a, int b, bool on) {
    if (a >= 0 && b >= 0 && a < num_hubs_ && b < num_hubs_ && a != b) {
        link_[a][b] = on;
        link_[b][a] = on;
    }
}

void World::reboot(int hub) {
    if (hub < 0 || hub >= num_hubs_) {
        return;
    }
    calibration_[hub].active = false;  // the open sessions were in RAM
    replicas_[hub].begin(uint8_t(hub), &stores_[hub]);
    engines_[hub].begin(&replicas_[hub], SIM_APP, &World::send_from_hub, &World::on_event, &contexts_[hub], now_ms_);
    begin_rounds(hub);  // RAM state lost; term, vote, log, model and samples come back from "flash"
}

void World::on_event(void* context, SyncEvent event, uint32_t id) {
    HubContext* hub = static_cast<HubContext*>(context);
    World* world = hub->world;
    world->events_[world->event_count_ % EVENT_LOG] = {world->now_ms_, uint8_t(hub->hub), uint8_t(event), id};
    world->event_count_++;
}

int World::packets_in_flight(PacketView* out, int capacity) const {
    int count = 0;
    for (int i = 0; i < MAX_IN_FLIGHT && count < capacity; i++) {
        const InFlight& packet = in_flight_[i];
        if (packet.used) {
            out[count++] = {packet.from, packet.to, packet.data[1], packet.sent_at_ms, packet.deliver_at_ms};
        }
    }
    return count;
}

void World::set_groups(const int group_of_hub[]) {
    for (int a = 0; a < num_hubs_; a++) {
        for (int b = 0; b < num_hubs_; b++) {
            link_[a][b] = group_of_hub[a] == group_of_hub[b];
        }
    }
}

void World::set_line() {
    for (int a = 0; a < num_hubs_; a++) {
        for (int b = 0; b < num_hubs_; b++) {
            link_[a][b] = a - b == 1 || b - a == 1;
        }
    }
}

void World::heal() {
    for (int a = 0; a < num_hubs_; a++) {
        for (int b = 0; b < num_hubs_; b++) {
            link_[a][b] = true;
        }
    }
}

void World::send_from_hub(void* context, const uint8_t* data, size_t length) {
    HubContext* hub = static_cast<HubContext*>(context);
    World* world = hub->world;
    if (world->observer_ != nullptr) {
        world->observer_(world->observer_context_, hub->hub, -1, data, length);
    }
    world->broadcast(hub->hub, data, length);
}

void World::broadcast(int from, const uint8_t* data, size_t length) {
    for (int to = 0; to < num_hubs_; to++) {
        if (to == from) {
            continue;
        }
        radio_.sent++;
        if (random_.chance(faults_.drop_rate)) {
            radio_.dropped++;
            continue;
        }
        queue_packet(from, to, data, length);
        if (random_.chance(faults_.duplicate_rate)) {
            radio_.duplicated++;
            queue_packet(from, to, data, length);
        }
    }
}

void World::queue_packet(int from, int to, const uint8_t* data, size_t length) {
    for (int i = 0; i < MAX_IN_FLIGHT; i++) {
        InFlight& packet = in_flight_[i];
        if (packet.used) {
            continue;
        }
        packet.used = true;
        packet.from = uint8_t(from);
        packet.to = uint8_t(to);
        packet.length = uint8_t(length);
        uint32_t spread = faults_.max_delay_ms - faults_.min_delay_ms + 1;
        packet.sent_at_ms = now_ms_;
        packet.deliver_at_ms = now_ms_ + faults_.min_delay_ms + random_.below(spread);
        std::memcpy(packet.data, data, length);
        if (random_.chance(faults_.corrupt_rate)) {
            radio_.corrupted++;
            packet.data[random_.below(uint32_t(length))] ^= uint8_t(1 + random_.below(255));
        }
        return;
    }
    radio_.overflowed++;
}

void World::deliver_due_packets() {
    for (int i = 0; i < MAX_IN_FLIGHT; i++) {
        InFlight& packet = in_flight_[i];
        if (!packet.used || packet.deliver_at_ms > now_ms_) {
            continue;
        }
        packet.used = false;
        // Checked on arrival, so packets in the air when a link drops are lost too.
        if (!link_[packet.from][packet.to]) {
            radio_.blocked++;
            continue;
        }
        radio_.delivered++;
        if (observer_ != nullptr) {
            observer_(observer_context_, packet.from, packet.to, packet.data, packet.length);
        }
        if (is_round_packet(packet.data, packet.length)) {
            if (rounds_enabled_) {
                rounds_[packet.to].on_packet(packet.data, packet.length, now_ms_);
            }
        } else {
            engines_[packet.to].on_packet(packet.data, packet.length, now_ms_);
        }
    }
}

void World::advance(uint32_t duration_ms) {
    uint32_t end_ms = now_ms_ + duration_ms;
    while (now_ms_ < end_ms) {
        now_ms_ += STEP_MS;
        deliver_due_packets();
        if (now_ms_ - last_flush_ms_ >= FLUSH_INTERVAL_MS) {
            for (int hub = 0; hub < num_hubs_; hub++) {
                replicas_[hub].flush();
            }
            last_flush_ms_ = now_ms_;
        }
        for (int hub = 0; hub < num_hubs_; hub++) {
            if (rounds_enabled_) {
                engines_[hub].set_model_version(uint16_t(rounds_[hub].model_round()));
            }
            engines_[hub].tick(now_ms_);
            if (rounds_enabled_) {
                rounds_[hub].tick(now_ms_);
            }
        }
    }
}

void World::teach_random(int hub) {
    Calibration& calibration = calibration_[hub];
    Replica& replica = replicas_[hub];
    if (!calibration.active) {
        if (next_user_ >= MAX_TRACKED_USERS) {
            return;
        }
        calibration.user = next_user_;
        if (replica.open_session(PayloadType::GestureBlend, calibration.user, calibration.gesture) != Result::Ok) {
            return;  // store full: this hub can't take a new person
        }
        if (replica.open_session(PayloadType::Gaze, calibration.user, calibration.gaze) != Result::Ok) {
            replica.close_session(calibration.gesture);
            return;
        }
        next_user_++;  // only people who actually got sessions get an id
        calibration.active = true;
    }
    int32_t features[FACE_FEATURES];
    for (int f = 0; f < FACE_FEATURES; f++) {
        features[f] = int32_t(random_.below(2001)) - 1000;
    }
    Result gesture = replica.add_gesture(calibration.gesture, int(random_.below(GESTURE_CLASSES)), features);
    Result gaze = replica.add_gaze(calibration.gaze, features, int32_t(random_.below(1001)), int32_t(random_.below(1001)));
    if (gesture == Result::Ok) {
        record_created(replica, calibration.gesture);
    }
    if (gaze == Result::Ok) {
        record_created(replica, calibration.gaze);
    }
    if (gesture == Result::UnknownSession && gaze == Result::UnknownSession) {
        calibration.active = false;  // this person's data was deleted while they sat here
        if (reseat_after_delete) {
            teach_random(hub);
        }
    }
}

void World::finish_user(int hub) {
    Calibration& calibration = calibration_[hub];
    if (calibration.active) {
        replicas_[hub].close_session(calibration.gesture);
        replicas_[hub].close_session(calibration.gaze);
        calibration.active = false;
    }
}

void World::finish_everyone() {
    for (int hub = 0; hub < num_hubs_; hub++) {
        finish_user(hub);
    }
}

void World::record_created(const Replica& replica, SlotKey key) {
    for (int i = 0; i < created_count_; i++) {
        if (created_[i].key == key) {
            return;
        }
    }
    if (created_count_ < MAX_CREATED) {
        SlotHeader header = {};
        header.key = key;
        header.user = calibration_[key.device].user;
        header.user_epoch = replica.user_epoch(header.user);  // what the slot was created with
        created_[created_count_++] = header;
    }
}

int World::wrongly_lost_slots() {
    int lost = 0;
    for (int i = 0; i < created_count_; i++) {
        if (truly_dead(created_[i])) {
            continue;  // deleted on purpose
        }
        for (int hub = 0; hub < num_hubs_; hub++) {
            SlotHeader header;
            if (!replicas_[hub].find_slot(created_[i].key.packed(), header)) {
                lost++;
            }
        }
    }
    return lost;
}

bool World::delete_random_slot(int hub) {
    Replica& replica = replicas_[hub];
    if (replica.slot_count() == 0 || deleted_key_count_ >= MAX_TOMBSTONES) {
        return false;
    }
    uint32_t key = replica.slot_header(int(random_.below(uint32_t(replica.slot_count())))).key.packed();
    if (replica.delete_slot(key) != Result::Ok) {
        return false;
    }
    deleted_keys_[deleted_key_count_++] = key;
    return true;
}

void World::delete_user(int hub, uint16_t user) {
    int removed = 0;
    if (user == 0 || user >= MAX_TRACKED_USERS || replicas_[hub].delete_user(user, removed) != Result::Ok) {
        return;
    }
    uint32_t epoch = replicas_[hub].user_epoch(user);
    if (epoch > deleted_epoch_[user]) {
        deleted_epoch_[user] = epoch;
    }
}

bool World::truly_dead(const SlotHeader& header) const {
    uint32_t key = header.key.packed();
    for (int i = 0; i < deleted_key_count_; i++) {
        if (deleted_keys_[i] == key) {
            return true;
        }
    }
    return header.user != 0 && header.user < MAX_TRACKED_USERS && header.user_epoch < deleted_epoch_[header.user];
}

int World::resurrected_slots() {
    int bad = 0;
    for (int hub = 0; hub < num_hubs_; hub++) {
        for (int i = 0; i < replicas_[hub].slot_count(); i++) {
            if (truly_dead(replicas_[hub].slot_header(i))) {
                bad++;
            }
        }
    }
    return bad;
}

bool World::totals_consistent() {
    static DigitsTotals digits;
    static GestureTotals gestures[2];
    static GazeTotals gaze;
    for (int hub = 0; hub < num_hubs_; hub++) {
        Replica& replica = replicas_[hub];
        if (replica.recount(digits, gestures, gaze) != Result::Ok ||
            std::memcmp(&gaze, &replica.gaze_totals(false), sizeof(gaze)) != 0 ||
            std::memcmp(&gestures[0], &replica.gesture_totals(PayloadType::GestureBlend, false), sizeof(gestures[0])) != 0) {
            return false;
        }
    }
    return true;
}

// Identical state everywhere, and every hub's running totals equal a fresh recount.
bool World::converged() {
    uint32_t digest = replicas_[0].digest();
    for (int hub = 1; hub < num_hubs_; hub++) {
        if (replicas_[hub].digest() != digest ||
            std::memcmp(&replicas_[hub].gaze_totals(false), &replicas_[0].gaze_totals(false), sizeof(GazeTotals)) != 0) {
            return false;
        }
    }
    return totals_consistent();
}

// ======================================================================================
// Scenario 1: partitions + deletions, including the hard case
// ======================================================================================

struct ScenarioResult {
    bool converged;
    int resurrected;  // must be 0
    int wrongly_lost;  // must be 0
    bool offline_case_tested;
    uint32_t heal_ms;
    uint32_t converge_ms;  // time from heal until all hubs were identical
    uint32_t samples;
    int slot_deletions;
    int user_deletions;
    int slots;
    int tombstones;
};

// Round 1 is fully connected. Round 2 is the hard case: one hub where someone is calibrating is
// cut off, that person's data is deleted elsewhere, and the cut-off hub keeps recording them.
// Rounds 3-4 split hubs randomly. Deletions happen at random throughout.
ScenarioResult run_scenario(World& world, uint64_t seed, int num_hubs, const FaultConfig& faults, bool verbose) {
    ScenarioResult result = {};
    world.reset(seed, num_hubs, faults);
    Random& random = world.random();

    const int rounds = 4;
    for (int round = 0; round < rounds; round++) {
        int groups[MAX_DEVICES];
        int isolated = -1;
        if (round == 0) {
            for (int hub = 0; hub < num_hubs; hub++) {
                groups[hub] = 0;
            }
        } else if (round == 1 && num_hubs >= 2) {
            isolated = int(random.below(uint32_t(num_hubs)));
            for (int hub = 0; hub < num_hubs; hub++) {
                groups[hub] = hub == isolated ? 1 : 0;
            }
        } else {
            int group_count = 2 + int(random.below(2));
            for (int hub = 0; hub < num_hubs; hub++) {
                groups[hub] = int(random.below(uint32_t(group_count)));
            }
        }
        world.set_groups(groups);
        if (verbose) {
            std::printf("t=%6.1fs  round %d: groups", world.now_ms() / 1000.0, round + 1);
            for (int hub = 0; hub < num_hubs; hub++) {
                std::printf(" %c:%d", 'A' + hub, groups[hub]);
            }
            std::printf("\n");
        }

        if (isolated >= 0) {
            world.teach_random(isolated);  // make sure someone is calibrating there
            uint16_t user = world.user_at(isolated);
            int elsewhere = (isolated + 1 + int(random.below(uint32_t(num_hubs - 1)))) % num_hubs;
            if (user != 0) {
                world.delete_user(elsewhere, user);  // pressed on a hub that can't reach the isolated one
                result.user_deletions++;
                result.offline_case_tested = true;
                if (verbose) {
                    std::printf("           user %u deleted at %c while still recording at cut-off hub %c\n", user,
                                'A' + elsewhere, 'A' + isolated);
                }
            }
        }

        uint32_t round_ms = 5000 + random.below(10001);
        for (uint32_t elapsed = 0; elapsed < round_ms; elapsed += 100) {
            int hub = int(random.below(uint32_t(num_hubs)));
            if (random.chance(0.5)) {
                world.teach_random(hub);
                result.samples++;
            }
            if (isolated >= 0 && random.chance(0.5)) {
                world.teach_random(isolated);  // the cut-off hub keeps recording its user
                result.samples++;
            }
            if (random.chance(0.01)) {
                world.finish_user(hub);
            }
            if (random.chance(0.012) && world.delete_random_slot(int(random.below(uint32_t(num_hubs))))) {
                result.slot_deletions++;
            }
            if (random.chance(0.002) && world.users_created() > 0) {
                world.delete_user(int(random.below(uint32_t(num_hubs))),
                                  uint16_t(1 + random.below(world.users_created())));
                result.user_deletions++;
            }
            world.advance(100);
        }
    }

    world.finish_everyone();
    world.heal();
    result.heal_ms = world.now_ms();
    if (verbose) {
        std::printf("t=%6.1fs  healed, calibration stopped (%u samples, %d slot deletions, %d user deletions)\n",
                    result.heal_ms / 1000.0, unsigned(result.samples), result.slot_deletions, result.user_deletions);
    }
    const uint32_t timeout_ms = 120000;
    while (world.now_ms() - result.heal_ms < timeout_ms) {
        world.advance(100);
        if (world.converged()) {
            result.converged = true;
            result.converge_ms = world.now_ms() - result.heal_ms;
            break;
        }
    }
    result.resurrected = world.resurrected_slots();
    result.wrongly_lost = world.wrongly_lost_slots();
    result.slots = world.replica(0).slot_count();
    result.tombstones = world.replica(0).tombstone_count();
    return result;
}

// ======================================================================================
// Scenario 2: more people than the store can hold
// ======================================================================================

struct CapacityResult {
    bool hit_cap;
    bool consistent;  // no corruption: every hub's totals equal a recount
    bool converged;
    uint32_t refused;
    int users;
};

CapacityResult run_capacity(World& world, uint64_t seed, const FaultConfig& faults) {
    CapacityResult result = {};
    world.reset(seed, 6, faults);
    Random& random = world.random();
    // 6 hubs, each seeing a new person every few seconds: well over MAX_SLOTS (each person = 2 slots).
    for (int step = 0; step < 600; step++) {
        int hub = int(random.below(6));
        world.teach_random(hub);
        if (random.chance(0.15)) {
            world.finish_user(hub);
        }
        world.advance(100);
    }
    world.finish_everyone();
    world.advance(30000);
    for (int hub = 0; hub < 6; hub++) {
        result.refused += world.replica(hub).stats().refused_store_full;
        if (world.replica(hub).slot_count() >= MAX_SLOTS) {
            result.hit_cap = true;
        }
    }
    result.consistent = world.totals_consistent();
    result.converged = world.converged();
    result.users = world.users_created();
    return result;
}

// ======================================================================================
// Scenario 3: relays in a line, and what broadcast saves
// ======================================================================================

constexpr int LINE_HUBS = 6;

struct HopsResult {
    bool ok;
    uint32_t slot_arrival_ms[LINE_HUBS];    // when hub i first had the slot created at hub 0
    uint32_t delete_arrival_ms[LINE_HUBS];  // when hub i first had the user's deletion
};

// Only neighbors can hear each other: A-B-C-D-E-F. Middle hubs have nobody calibrating;
// they just store and forward. A person calibrates gaze at A (9 dots x 15 samples).
HopsResult run_hops(World& world, uint64_t seed, const FaultConfig& faults) {
    HopsResult result = {};
    world.reset(seed, LINE_HUBS, faults);
    world.set_line();
    world.advance(3000);  // let heartbeats settle
    Replica& origin = world.replica(0);
    SlotKey key;
    const uint16_t user = 1;
    origin.open_session(PayloadType::Gaze, user, key);
    int32_t features[FACE_FEATURES] = {};
    for (int i = 0; i < 135; i++) {
        for (int f = 0; f < FACE_FEATURES; f++) {
            features[f] = int32_t(world.random().below(2001)) - 1000;
        }
        origin.add_gaze(key, features, int32_t(world.random().below(1001)), int32_t(world.random().below(1001)));
    }
    origin.close_session(key);
    uint32_t start = world.now_ms();
    bool all = false;
    for (int hub = 0; hub < LINE_HUBS; hub++) {
        result.slot_arrival_ms[hub] = hub == 0 ? 0 : UINT32_MAX;
    }
    while (!all && world.now_ms() - start < 120000) {
        world.advance(20);
        all = true;
        for (int hub = 1; hub < LINE_HUBS; hub++) {
            SlotHeader header;
            if (result.slot_arrival_ms[hub] == UINT32_MAX && world.replica(hub).find_slot(key.packed(), header)) {
                result.slot_arrival_ms[hub] = world.now_ms() - start;
            }
            all = all && result.slot_arrival_ms[hub] != UINT32_MAX;
        }
    }
    if (!all) {
        return result;
    }

    int removed = 0;
    origin.delete_user(user, removed);
    start = world.now_ms();
    all = false;
    for (int hub = 0; hub < LINE_HUBS; hub++) {
        result.delete_arrival_ms[hub] = hub == 0 ? 0 : UINT32_MAX;
    }
    while (!all && world.now_ms() - start < 120000) {
        world.advance(20);
        all = true;
        for (int hub = 1; hub < LINE_HUBS; hub++) {
            if (result.delete_arrival_ms[hub] == UINT32_MAX && world.replica(hub).user_epoch(user) > 0) {
                result.delete_arrival_ms[hub] = world.now_ms() - start;
            }
            all = all && result.delete_arrival_ms[hub] != UINT32_MAX;
        }
    }
    result.ok = all;
    return result;
}

// Fully connected, no faults: one slot created at A. How many chunks did A send, compared
// with sending a separate copy to every hub?
struct BroadcastResult {
    uint32_t chunks_sent_total;
    int chunks_per_slot;
    int receivers;
};

BroadcastResult run_broadcast(World& world, int num_hubs) {
    FaultConfig perfect = {0, 0, 0, 1, 20};
    world.reset(7, num_hubs, perfect);
    world.advance(3000);
    Replica& origin = world.replica(0);
    SlotKey key;
    origin.open_session(PayloadType::Gaze, 1, key);
    int32_t features[FACE_FEATURES] = {};
    origin.add_gaze(key, features, 500, 500);
    origin.close_session(key);
    uint32_t before = 0;
    for (int hub = 0; hub < num_hubs; hub++) {
        before += world.engine(hub).stats().chunks_sent;
    }
    world.advance(20000);
    BroadcastResult result = {};
    for (int hub = 0; hub < num_hubs; hub++) {
        result.chunks_sent_total += world.engine(hub).stats().chunks_sent;
    }
    result.chunks_sent_total -= before;
    uint8_t buffer[MAX_ENCODED_SLOT_BYTES];
    result.chunks_per_slot = chunks_for(origin.read_slot(key.packed(), buffer, sizeof(buffer)));
    result.receivers = num_hubs - 1;
    return result;
}

// ======================================================================================
// Pointer model: Raft-coordinated FedAvg (rounds.h)
// ======================================================================================

// A synthetic person: how their head and eyes move when they point at screen position (u, v).
// The curve (tanh) means the screen position is a non-linear function of the face numbers, so a
// linear model has something to miss. A stand-in for real people, not a model of them.
struct Person {
    double scale;
    double yaw_offset;
    double pitch_offset;
    double nose_x;
    double nose_y;
    double iris_gain;
    double size;
};

static double gaussian(Random& random) {
    double u1 = (random.next() + 1.0) / 4294967297.0;
    double u2 = (random.next() + 1.0) / 4294967297.0;
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
}

static Person make_person(Random& random) {
    Person p;
    p.scale = 0.8 + 0.4 * (random.below(1001) / 1000.0);
    p.yaw_offset = 0.06 * gaussian(random);
    p.pitch_offset = 0.05 * gaussian(random);
    p.nose_x = 60 * gaussian(random);
    p.nose_y = 60 * gaussian(random);
    p.iris_gain = 0.7 + 0.6 * (random.below(1001) / 1000.0);
    p.size = 80 * gaussian(random);
    return p;
}

static void person_features(const Person& p, double u, double v, Random& random, int32_t out[FACE_FEATURES]) {
    double yaw = p.scale * 0.35 * std::tanh(2.2 * (u - 0.5)) + p.yaw_offset;  // radians
    double pitch = p.scale * 0.28 * std::tanh(2.0 * (v - 0.5)) + p.pitch_offset;
    double raw[FACE_FEATURES] = {
        yaw * 1000 + 8 * gaussian(random),
        pitch * 1000 + 8 * gaussian(random),
        15 * gaussian(random),
        -0.9 * yaw * 1000 + p.nose_x + 10 * gaussian(random),
        0.8 * pitch * 1000 + p.nose_y + 10 * gaussian(random),
        p.iris_gain * (u - 0.5) * 300 + 20 * gaussian(random),
        -300 + p.iris_gain * (v - 0.5) * 200 + 20 * gaussian(random),
        p.iris_gain * (u - 0.5) * 300 + 20 * gaussian(random),
        -300 + p.iris_gain * (v - 0.5) * 200 + 20 * gaussian(random),
        560 + p.size + 5 * gaussian(random),
        (u - 0.5) * 400 + 40 * gaussian(random),
        (v - 0.5) * 300 + 40 * gaussian(random),
    };
    for (int f = 0; f < FACE_FEATURES; f++) {
        double value = raw[f] > MAX_FEATURE_VALUE ? MAX_FEATURE_VALUE : (raw[f] < -MAX_FEATURE_VALUE ? -MAX_FEATURE_VALUE : raw[f]);
        out[f] = int32_t(std::lround(value));
    }
}

struct RaftResult {
    int violations;          // two leaders in a term, or different entries at one index
    bool first_model;        // every hub got a model after the first calibrations
    uint32_t first_model_ms;
    bool minority_stalled;   // the 2-hub side of a 3/2 split committed nothing new
    bool majority_progressed;
    bool converged;          // after healing: every hub holds the same model
    bool deletion_done;      // deleted person's samples gone everywhere, model retrained without them
    uint32_t retrain_ms;     // deletion -> every hub has a model trained after it
    uint32_t rounds;
    uint32_t elections;
    uint32_t round_packets;
    uint32_t seconds;
    double rmse_fedavg;      // on held-out points of the remaining people, x1000 of the screen
    double rmse_central;     // same network trained on all samples in one place
    double rmse_ridge;       // the CRDT's exact ridge model on the same samples
};

static bool all_have_model(World& world, int hubs, uint32_t min_epoch_sum) {
    uint32_t crc = world.rounds(0).status(world.now_ms()).state.model_crc;
    for (int hub = 0; hub < hubs; hub++) {
        RoundStatus s = world.rounds(hub).status(world.now_ms());
        if (!s.model_ready || s.state.model_crc != crc || world.rounds(hub).model().epoch_sum < min_epoch_sum) {
            return false;
        }
    }
    return crc != 0;
}

static void add_person_samples(World& world, int hub, uint16_t user, const Person& person, int count) {
    int32_t features[FACE_FEATURES];
    for (int i = 0; i < count; i++) {
        int32_t tx = int32_t(world.random().below(1001));
        int32_t ty = int32_t(world.random().below(1001));
        person_features(person, tx / 1000.0, ty / 1000.0, world.random(), features);
        world.rounds(hub).add_sample(user, features, tx, ty);
    }
}

RaftResult run_raft(World& world, uint64_t seed, const FaultConfig& faults, bool verbose) {
    constexpr int HUBS = 5;
    RaftResult result = {};
    world.reset(seed, HUBS, faults, true);
    Person people[HUBS];
    for (int hub = 0; hub < HUBS; hub++) {
        people[hub] = make_person(world.random());
    }
    world.advance(5000);  // a leader gets elected

    // 1. Everyone calibrates at their own hub; samples stay there.
    for (int hub = 0; hub < HUBS; hub++) {
        add_person_samples(world, hub, uint16_t(hub + 1), people[hub], 120);
    }
    uint32_t start = world.now_ms();
    while (world.now_ms() - start < 60000 && !all_have_model(world, HUBS, 0)) {
        world.advance(100);
    }
    result.first_model = all_have_model(world, HUBS, 0);
    result.first_model_ms = world.now_ms() - start;
    world.advance(20000);
    if (verbose) {
        RoundStatus s = world.rounds(0).status(world.now_ms());
        std::printf("t=%5.1fs  every hub has model of round %u after %.1f s; leader %c, term %u\n",
                    world.now_ms() / 1000.0, unsigned(s.state.model_round), result.first_model_ms / 1000.0,
                    s.leader >= 0 ? 'A' + s.leader : '?', unsigned(s.term));
    }

    // 2. Split 3/2. Both sides get new samples; only the majority can finish rounds.
    const int groups[HUBS] = {0, 0, 0, 1, 1};
    world.set_groups(groups);
    uint32_t applied_at_split = world.raft_applied_max();
    uint32_t minority_round = world.rounds(3).status(world.now_ms()).state.model_round;
    uint32_t majority_round = world.rounds(0).status(world.now_ms()).state.model_round;
    add_person_samples(world, 0, 1, people[0], 40);
    add_person_samples(world, 3, 4, people[3], 40);
    add_person_samples(world, 4, 5, people[4], 40);
    world.advance(20000);
    // At most a round that a majority had already accepted before the split may still finish.
    (void)applied_at_split;
    bool stalled = true;
    for (int hub = 3; hub < HUBS; hub++) {
        RoundStatus s = world.rounds(hub).status(world.now_ms());
        if (s.state.model_round > minority_round + 1) {
            stalled = false;
        }
    }
    result.minority_stalled = stalled;
    result.majority_progressed = world.rounds(0).status(world.now_ms()).state.model_round > majority_round;
    if (verbose) {
        std::printf("t=%5.1fs  split {A,B,C} | {D,E} for 20 s: majority went from round %u to %u; minority %s at %u\n",
                    world.now_ms() / 1000.0, unsigned(majority_round),
                    unsigned(world.rounds(0).status(world.now_ms()).state.model_round),
                    stalled ? "stayed" : "MOVED", unsigned(minority_round));
    }

    // 3. Heal, and power-cycle one hub on the way.
    world.heal();
    world.advance(5000);
    int rebooted = int(world.random().below(HUBS));
    world.reboot(rebooted);
    uint32_t healed = world.now_ms();
    while (world.now_ms() - healed < 30000 && !all_have_model(world, HUBS, 0)) {
        world.advance(100);  // rounds may still be running: agree within 30 s
    }
    result.converged = all_have_model(world, HUBS, 0);
    if (verbose) {
        std::printf("t=%5.1fs  healed, hub %c rebooted: %s\n", world.now_ms() / 1000.0, 'A' + rebooted,
                    result.converged ? "every hub holds the same model" : "NOT converged");
    }

    // 4. Delete person C at hub E. The model must be retrained without C's samples.
    world.delete_user(4, 3);
    uint32_t deleted_at = world.now_ms();
    uint32_t epochs = world.replica(4).epoch_sum();
    while (world.now_ms() - deleted_at < 90000 && !all_have_model(world, HUBS, epochs)) {
        world.advance(100);
    }
    result.retrain_ms = world.now_ms() - deleted_at;
    bool retrained = all_have_model(world, HUBS, epochs);
    bool samples_gone = true;  // no hub may still hold a sample of person C (user 3)
    for (int hub = 0; hub < HUBS; hub++) {
        PointerSample sample;
        for (int i = 0; i < world.samples(hub).count(); i++) {
            if (world.samples(hub).read(i, sample) && sample.user == 3) {
                samples_gone = false;
            }
        }
    }
    result.deletion_done = retrained && samples_gone;
    if (verbose) {
        std::printf("t=%5.1fs  person C deleted at hub E: hub C kept %d of their samples; every hub retrained "
                    "without them: %s (%.1f s)\n",
                    world.now_ms() / 1000.0, world.rounds(2).status(world.now_ms()).own_samples,
                    retrained ? "yes" : "NO", result.retrain_ms / 1000.0);
    }
    world.advance(20000);  // let the rounds after the reset finish

    // 5. Accuracy on held-out points of the remaining people.
    const ModelBlob& model = world.rounds(0).model();
    Mlp central;
    central.init(MLP_INIT_SEED);
    GazeTotals totals = {};
    // Pool exactly the samples the hubs hold (the experiment may look; the hubs never share them).
    static PointerSample pooled[MAX_POINTER_SAMPLES * HUBS];
    int pooled_count = 0;
    for (int hub = 0; hub < HUBS; hub++) {
        for (int i = 0; i < world.samples(hub).count(); i++) {
            world.samples(hub).read(i, pooled[pooled_count++]);
        }
    }
    GazePayload one;
    for (int i = 0; i < pooled_count; i++) {
        int32_t features[FACE_FEATURES];
        for (int f = 0; f < FACE_FEATURES; f++) {
            features[f] = pooled[i].features[f];
        }
        gaze_sample(one, features, pooled[i].target_x, pooled[i].target_y);
        accumulate(totals.values, one.values, GazePayload::VALUES, +1);
    }
    for (int epoch = 0; epoch < 60; epoch++) {
        for (int i = 0; i < pooled_count; i++) {
            const PointerSample& sample = pooled[(i * 7919 + epoch * 31) % pooled_count];
            int32_t features[FACE_FEATURES];
            for (int f = 0; f < FACE_FEATURES; f++) {
                features[f] = sample.features[f];
            }
            central.train(features, sample.target_x, sample.target_y, MLP_LEARNING_RATE);
        }
    }
    GazeModel ridge = {};
    ridge.fit(totals, totals, 1.0, GAZE_RIDGE_ALPHA);
    double error_fedavg = 0, error_central = 0, error_ridge = 0;
    int tests = 0;
    Random test_random;
    test_random.seed(seed + 777);
    for (int hub = 0; hub < HUBS; hub++) {
        if (hub == 2) {
            continue;
        }
        for (int gy = 0; gy < 7; gy++) {
            for (int gx = 0; gx < 7; gx++) {
                double u = 0.05 + 0.15 * gx;
                double v = 0.05 + 0.15 * gy;
                int32_t features[FACE_FEATURES];
                person_features(people[hub], u, v, test_random, features);
                float fx = 0, fy = 0;
                model.mlp.predict(features, fx, fy);
                error_fedavg += (fx - u) * (fx - u) + (fy - v) * (fy - v);
                central.predict(features, fx, fy);
                error_central += (fx - u) * (fx - u) + (fy - v) * (fy - v);
                double rx = 0, ry = 0;
                ridge.predict(features, rx, ry);
                error_ridge += (rx - u) * (rx - u) + (ry - v) * (ry - v);
                tests++;
            }
        }
    }
    result.rmse_fedavg = std::sqrt(error_fedavg / (2.0 * tests)) * 1000;
    result.rmse_central = std::sqrt(error_central / (2.0 * tests)) * 1000;
    result.rmse_ridge = std::sqrt(error_ridge / (2.0 * tests)) * 1000;
    for (int hub = 0; hub < HUBS; hub++) {
        result.rounds = world.rounds(hub).stats().rounds_committed > result.rounds ? world.rounds(hub).stats().rounds_committed
                                                                                  : result.rounds;
        result.elections += world.rounds(hub).stats().elections;
        result.round_packets += world.rounds(hub).stats().packets_sent;
    }
    result.seconds = world.now_ms() / 1000;
    result.violations = world.raft_violations();
    if (verbose) {
        std::printf("t=%5.1fs  held-out error (x1000 of the screen): FedAvg MLP %.0f, same MLP trained centrally %.0f, "
                    "ridge %.0f\n",
                    world.now_ms() / 1000.0, result.rmse_fedavg, result.rmse_central, result.rmse_ridge);
        std::printf("          %u rounds committed, %u elections, %u round packets (%.1f per hub per second), "
                    "Raft safety violations: %d\n",
                    unsigned(result.rounds), unsigned(result.elections), unsigned(result.round_packets),
                    result.round_packets / double(HUBS) / (world.now_ms() / 1000.0), result.violations);
    }
    return result;
}

}  // namespace sim

// Not built into the unit tests or the playground, which have their own entry points.
#if !defined(PIO_UNIT_TESTING) && !defined(SIM_NO_MAIN)

static sim::World world;  // tens of MB: too big for the stack

static const sim::FaultConfig FAULTS = {
    0.20,  // drop 20% of packets
    0.10,  // duplicate 10%
    0.01,  // corrupt 1%
    1,     // delay 1-80 ms, which also reorders packets
    80,
};

static void print_run(const sim::ScenarioResult& result, int num_hubs) {
    const sim::RadioStats& radio = world.radio_stats();
    std::printf("\nradio: %u sent, %u delivered, %u dropped, %u blocked by partition, %u duplicated, %u corrupted\n",
                unsigned(radio.sent), unsigned(radio.delivered), unsigned(radio.dropped), unsigned(radio.blocked),
                unsigned(radio.duplicated), unsigned(radio.corrupted));
    std::printf("hub  slots  tombstones  digest    slots applied  crc failures  abandoned\n");
    for (int hub = 0; hub < num_hubs; hub++) {
        const SyncStats& stats = world.engine(hub).stats();
        std::printf("%c    %5d  %10d  %08X  %13u  %12u  %9u\n", 'A' + hub, world.replica(hub).slot_count(),
                    world.replica(hub).tombstone_count(), unsigned(world.replica(hub).digest()),
                    unsigned(stats.slots_applied), unsigned(stats.crc_failures), unsigned(stats.transfers_abandoned));
    }
    std::printf("\nslots that should be deleted but exist somewhere: %d\n", result.resurrected);
    std::printf("slots missing although nobody deleted them: %d\n", result.wrongly_lost);
    if (result.converged) {
        std::printf("CONVERGED %.1f s after healing: all %d hubs identical (%d slots, %d tombstones)\n",
                    result.converge_ms / 1000.0, num_hubs, result.slots, result.tombstones);
    } else {
        std::printf("NOT CONVERGED within the timeout\n");
    }
}

static int run_seeds(int seeds) {
    int converged = 0;
    int clean = 0;
    int nothing_lost = 0;
    int offline_cases = 0;
    int slot_deletions = 0;
    int user_deletions = 0;
    uint32_t slowest_ms = 0;
    double total_ms = 0;
    for (int seed = 1; seed <= seeds; seed++) {
        sim::ScenarioResult result = sim::run_scenario(world, uint64_t(seed), 6, FAULTS, false);
        slot_deletions += result.slot_deletions;
        user_deletions += result.user_deletions;
        offline_cases += result.offline_case_tested ? 1 : 0;
        if (!result.offline_case_tested && std::getenv("SIM_DEBUG")) {
            std::printf("seed %d: hard case not tested\n", seed);
        }
        if (result.resurrected == 0) {
            clean++;
        }
        if (result.wrongly_lost == 0) {
            nothing_lost++;
        }
        if (result.converged) {
            converged++;
            total_ms += result.converge_ms;
            slowest_ms = result.converge_ms > slowest_ms ? result.converge_ms : slowest_ms;
        }
        if (!result.converged || result.resurrected != 0 || result.wrongly_lost != 0) {
            std::printf("seed %d FAILED: converged=%d resurrected=%d wrongly_lost=%d (replay: program %d 6)\n", seed,
                        result.converged ? 1 : 0, result.resurrected, result.wrongly_lost, seed);
        }
    }
    std::printf("%d seeds, 6 hubs, %d slot deletions and %d user deletions in total\n", seeds, slot_deletions,
                user_deletions);
    std::printf("  converged:                      %d/%d (after healing: average %.1f s, slowest %.1f s)\n",
                converged, seeds, converged ? total_ms / converged / 1000.0 : 0.0, slowest_ms / 1000.0);
    std::printf("  no deleted slot came back:      %d/%d\n", clean, seeds);
    std::printf("  nothing deleted by mistake:     %d/%d\n", nothing_lost, seeds);
    std::printf("  offline-during-deletion tested: %d/%d\n", offline_cases, seeds);
    return converged == seeds && clean == seeds && nothing_lost == seeds ? 0 : 1;
}

static int run_capacity_seeds(int seeds) {
    int hit = 0;
    int consistent = 0;
    int converged = 0;
    uint32_t refused = 0;
    int users = 0;
    for (int seed = 1; seed <= seeds; seed++) {
        sim::CapacityResult result = sim::run_capacity(world, uint64_t(seed), FAULTS);
        hit += result.hit_cap ? 1 : 0;
        consistent += result.consistent ? 1 : 0;
        converged += result.converged ? 1 : 0;
        refused += result.refused;
        users += result.users;
    }
    std::printf("%d seeds, 6 hubs, %.0f people per run on average (2 slots each, MAX_SLOTS = %d)\n", seeds,
                double(users) / seeds, MAX_SLOTS);
    std::printf("  runs that hit the store limit:  %d/%d (%u incoming slots refused in total)\n", hit, seeds,
                unsigned(refused));
    std::printf("  totals still exact (no corruption): %d/%d\n", consistent, seeds);
    std::printf("  converged anyway:               %d/%d (not expected above the limit)\n", converged, seeds);
    return consistent == seeds ? 0 : 1;
}

static int run_hops_seeds(int seeds) {
    double slot_sum[sim::LINE_HUBS] = {};
    double delete_sum[sim::LINE_HUBS] = {};
    uint32_t slot_max[sim::LINE_HUBS] = {};
    uint32_t delete_max[sim::LINE_HUBS] = {};
    int ok = 0;
    for (int seed = 1; seed <= seeds; seed++) {
        sim::HopsResult result = sim::run_hops(world, uint64_t(seed), FAULTS);
        if (!result.ok) {
            std::printf("seed %d: did not reach every hub\n", seed);
            continue;
        }
        ok++;
        for (int hub = 1; hub < sim::LINE_HUBS; hub++) {
            slot_sum[hub] += result.slot_arrival_ms[hub];
            delete_sum[hub] += result.delete_arrival_ms[hub];
            slot_max[hub] = result.slot_arrival_ms[hub] > slot_max[hub] ? result.slot_arrival_ms[hub] : slot_max[hub];
            delete_max[hub] = result.delete_arrival_ms[hub] > delete_max[hub] ? result.delete_arrival_ms[hub] : delete_max[hub];
        }
    }
    std::printf("Line A-B-C-D-E-F (neighbors only), same faults, %d/%d seeds reached every hub\n", ok, seeds);
    std::printf("hops  gaze slot arrives (avg / max)   deletion arrives (avg / max)\n");
    for (int hub = 1; hub < sim::LINE_HUBS; hub++) {
        std::printf("%4d  %8.2f s / %6.2f s          %8.2f s / %6.2f s\n", hub,
                    ok ? slot_sum[hub] / ok / 1000.0 : 0.0, slot_max[hub] / 1000.0,
                    ok ? delete_sum[hub] / ok / 1000.0 : 0.0, delete_max[hub] / 1000.0);
    }
    std::printf("\nBroadcast: one gaze slot created at A, no packet loss\n");
    std::printf("hubs  receivers  chunks per copy  chunks actually sent  separate copies would need\n");
    for (int hubs = 2; hubs <= MAX_DEVICES; hubs += 2) {
        sim::BroadcastResult result = sim::run_broadcast(world, hubs);
        std::printf("%4d  %9d  %15d  %20u  %26d\n", hubs, result.receivers, result.chunks_per_slot,
                    unsigned(result.chunks_sent_total), result.chunks_per_slot * result.receivers);
    }
    return ok == seeds ? 0 : 1;
}

// --hub: the face-mode text protocol (firmware/face_app.h) on stdin/stdout, so the desktop app in
// app/ runs without a board. Same FaceApp code as the firmware, attached to hub A of hubs that all
// hear each other (like boards on a desk); the world advances in real time. Ends when stdin closes.
// One extra line, for demos: "SIM ISOLATE <letter> <1|0>" cuts that hub off from all others (or
// reconnects it); answered with "0 SIM ISOLATED <letter> <1|0>".
#include <sys/select.h>
#include <unistd.h>

#include <chrono>

#include "face_app.h"

static FaceApp hub_app;

static void hub_write_line(void* context, const char* line) {
    (void)context;
    std::fputs(line, stdout);
    std::fputc('\n', stdout);
}

static uint32_t hub_micros() {
    using namespace std::chrono;
    return uint32_t(duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count());
}

static void hub_observe(void* context, int from, int to, const uint8_t* data, size_t length) {
    (void)context;
    if (to == 0) {
        hub_app.on_radio_packet(data, length, 0, world.now_ms());  // 0: no RSSI in the simulator
    } else if (to < 0 && from == 0) {
        hub_app.on_radio_send(data, length);
    }
}

static int run_hub(int num_hubs) {
    const sim::FaultConfig hub_faults = {0.10, 0.02, 0.005, 2, 20};  // same as the page's simulated hub
    world.reset(1, num_hubs, hub_faults, true);  // with the pointer model's Raft rounds; all in range
    world.set_observer(hub_observe, nullptr);
    int events_forwarded = world.event_count();
    hub_app.begin('A', sim::SIM_APP, &world.replica(0), &world.engine(0), hub_write_line, hub_micros, nullptr);
    hub_app.set_rounds(&world.rounds(0));
    hub_app.boot();
    std::fflush(stdout);

    char line[FACE_MAX_LINE + 1];
    size_t length = 0;
    bool too_long = false;
    auto start = std::chrono::steady_clock::now();
    uint32_t world_start_ms = world.now_ms();
    while (true) {
        fd_set readable;
        FD_ZERO(&readable);
        FD_SET(STDIN_FILENO, &readable);
        timeval wait = {0, 5000};  // 5 ms, one world step
        if (select(STDIN_FILENO + 1, &readable, nullptr, nullptr, &wait) > 0) {
            char chunk[512];
            ssize_t got = read(STDIN_FILENO, chunk, sizeof(chunk));
            if (got <= 0) {
                return 0;  // the app closed the pipe
            }
            for (ssize_t i = 0; i < got; i++) {
                char c = chunk[i];
                if (c == '\r') {
                    continue;
                }
                if (c != '\n') {
                    if (length < FACE_MAX_LINE) {
                        line[length++] = c;
                    } else {
                        too_long = true;  // drop the rest, like the firmware
                    }
                    continue;
                }
                line[length] = '\0';
                char letter = 0;
                int on = 0;
                if (too_long) {
                    std::printf("0 ERR BAD_LINE\n");  // same as the firmware
                } else if (std::sscanf(line, "SIM ISOLATE %c %d", &letter, &on) == 2 ||
                           std::sscanf(line, "%*u SIM ISOLATE %c %d", &letter, &on) == 2) {  // with or without an id
                    int hub = letter - 'A';
                    if (hub >= 0 && hub < num_hubs) {
                        for (int other = 0; other < num_hubs; other++) {
                            world.set_link(hub, other, on == 0);
                        }
                        std::printf("0 SIM ISOLATED %c %d\n", letter, on ? 1 : 0);
                    }
                } else if (length > 0) {
                    hub_app.handle_line(line, world.now_ms());
                }
                length = 0;
                too_long = false;
            }
        }
        // Catch the world up with the wall clock, forwarding hub A's sync events.
        auto elapsed = std::chrono::steady_clock::now() - start;
        uint32_t target_ms =
            world_start_ms + uint32_t(std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count());
        while (world.now_ms() + sim::World::STEP_MS <= target_ms) {
            world.advance(sim::World::STEP_MS);
            int fresh = world.event_count() - events_forwarded;
            if (fresh > sim::World::EVENT_LOG) {
                fresh = sim::World::EVENT_LOG;
            }
            for (int i = fresh - 1; i >= 0; i--) {
                const sim::World::EventView& event = world.event(i);
                if (event.hub == 0) {
                    hub_app.on_sync_event(SyncEvent(event.kind), event.id);
                }
            }
            events_forwarded = world.event_count();
            hub_app.tick(world.now_ms());
        }
        std::fflush(stdout);
    }
}

// --raft N: the pointer model's consensus rounds over the same faulty radio, N seeds.
static int run_raft_seeds(int seeds) {
    int checks[7] = {};
    double first = 0, retrain = 0, fedavg = 0, central = 0, ridge = 0, rounds = 0, elections = 0, packets = 0;
    uint32_t retrain_max = 0;
    for (int seed = 1; seed <= seeds; seed++) {
        sim::RaftResult r = sim::run_raft(world, uint64_t(seed), FAULTS, seeds == 1);
        checks[0] += r.violations == 0;
        checks[1] += r.first_model;
        checks[2] += r.minority_stalled;
        checks[3] += r.majority_progressed;
        checks[4] += r.converged;
        checks[5] += r.deletion_done;
        first += r.first_model_ms / 1000.0;
        retrain += r.retrain_ms / 1000.0;
        retrain_max = r.retrain_ms > retrain_max ? r.retrain_ms : retrain_max;
        fedavg += r.rmse_fedavg;
        central += r.rmse_central;
        ridge += r.rmse_ridge;
        rounds += r.rounds;
        elections += r.elections;
        packets += r.round_packets / 5.0 / r.seconds;
        if (seeds > 1 && (r.violations || !r.first_model || !r.minority_stalled || !r.majority_progressed ||
                          !r.converged || !r.deletion_done)) {
            std::printf("seed %d: violations %d first %d stalled %d progressed %d converged %d deletion %d\n", seed,
                        r.violations, r.first_model, r.minority_stalled, r.majority_progressed, r.converged,
                        r.deletion_done);
        }
    }
    std::printf("\nPointer model, Raft + FedAvg, 5 hubs, faults: drop %.0f%%, duplicate %.0f%%, corrupt %.0f%%, "
                "delay %u-%u ms\n",
                FAULTS.drop_rate * 100, FAULTS.duplicate_rate * 100, FAULTS.corrupt_rate * 100,
                unsigned(FAULTS.min_delay_ms), unsigned(FAULTS.max_delay_ms));
    std::printf("  no Raft safety violation:        %d/%d (one leader per term, same entry at every index)\n", checks[0], seeds);
    std::printf("  every hub got a model:           %d/%d (average %.1f s after calibrating)\n", checks[1], seeds, first / seeds);
    std::printf("  minority (2 of 5) stalled:       %d/%d\n", checks[2], seeds);
    std::printf("  majority (3 of 5) kept going:    %d/%d\n", checks[3], seeds);
    std::printf("  same model everywhere after heal: %d/%d (within 30 s; one hub rebooted)\n", checks[4], seeds);
    std::printf("  deletion retrained everywhere:   %d/%d (average %.1f s, slowest %.1f s; samples gone)\n", checks[5],
                seeds, retrain / seeds, retrain_max / 1000.0);
    std::printf("  held-out error, x1000 of screen: FedAvg MLP %.0f | central MLP %.0f | ridge (CRDT) %.0f\n",
                fedavg / seeds, central / seeds, ridge / seeds);
    std::printf("  per run: %.0f rounds, %.1f elections, %.1f round packets per hub per second\n", rounds / seeds,
                elections / seeds, packets / seeds);
    bool ok = true;
    for (int i = 0; i < 6; i++) {
        ok = ok && checks[i] == seeds;
    }
    return ok ? 0 : 1;
}

int main(int argc, char** argv) {
    if (argc >= 2 && std::strcmp(argv[1], "--hub") == 0) {
        int hubs = argc >= 3 ? std::atoi(argv[2]) : 3;
        if (hubs < 1 || hubs > MAX_DEVICES) {
            std::printf("hubs must be 1-%d\n", MAX_DEVICES);
            return 1;
        }
        return run_hub(hubs);
    }
    if (argc == 3 && std::strcmp(argv[1], "--seeds") == 0) {
        return run_seeds(std::atoi(argv[2]));
    }
    if (argc == 3 && std::strcmp(argv[1], "--capacity") == 0) {
        return run_capacity_seeds(std::atoi(argv[2]));
    }
    if (argc == 3 && std::strcmp(argv[1], "--hops") == 0) {
        return run_hops_seeds(std::atoi(argv[2]));
    }
    if (argc >= 2 && std::strcmp(argv[1], "--raft") == 0) {
        return run_raft_seeds(argc >= 3 ? std::atoi(argv[2]) : 1);
    }
    uint64_t seed = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 1;
    int num_hubs = argc > 2 ? std::atoi(argv[2]) : 6;
    if (num_hubs < 2 || num_hubs > MAX_DEVICES) {
        std::printf("hubs must be 2-%d\n", MAX_DEVICES);
        return 1;
    }
    std::printf("seed %llu, %d hubs, faults: drop %.0f%%, duplicate %.0f%%, corrupt %.0f%%, delay %u-%u ms\n",
                (unsigned long long)seed, num_hubs, FAULTS.drop_rate * 100, FAULTS.duplicate_rate * 100,
                FAULTS.corrupt_rate * 100, unsigned(FAULTS.min_delay_ms), unsigned(FAULTS.max_delay_ms));
    sim::ScenarioResult result = sim::run_scenario(world, seed, num_hubs, FAULTS, true);
    print_run(result, num_hubs);
    return result.converged && result.resurrected == 0 && result.wrongly_lost == 0 ? 0 : 1;
}

#endif
