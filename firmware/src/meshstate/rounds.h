#pragma once

// Pointer model trained by federated learning (FedAvg), with rounds coordinated by Raft.
//
// Why this is different from the rest of the library: gesture and ridge statistics are sums, so
// any two copies merge exactly in any order (a CRDT: always available, even when the mesh is
// split). A neural network can't be merged like that: averaging two networks trained on
// different data is only meaningful if everyone agrees which model each round started from and
// which updates went into it. So the pointer MLP uses consensus instead:
//
//   1. The Raft leader appends "round r starts from model M" to the replicated log.
//   2. Once that entry is committed, every hub trains M on its OWN samples (raw samples never
//      leave the hub) and offers its weights to the leader.
//   3. The leader averages the weights, weighted by sample counts (FedAvg), and appends
//      "round r produced model M'". The entry commits once a majority of hubs hold M'.
//
// Committed entries never change and are the same on every hub (Raft's guarantee), so every hub
// uses the same model sequence. The price: a minority side of a split mesh cannot finish rounds
// (consistency over availability), while gestures keep learning on both sides.
//
// Deleting a user: a sum can subtract the person's data exactly; a network can't "unlearn". When
// the deletion counters (from the CRDT) go up, the leader starts the next round from fresh
// weights, and hubs won't use a model trained before a deletion they know about.
//
// Assumes every member hears every other member directly (one radio hop), like boards on a desk.
// A member out of the leader's range just stops getting new models (PreVote keeps it from
// disrupting the others); a leader that can't reach a majority steps down (CheckQuorum).

#include <cstddef>
#include <cstdint>

#include "meshstate.h"
#include "replica.h"
#include "sync.h"  // PACKET_MAGIC: same radio, same packet start

namespace meshstate {

// ======================================================================================
// The pointer MLP: 12 face numbers -> 16 tanh units -> screen x, y (0-1)
// ======================================================================================

constexpr int MLP_INPUTS = FACE_FEATURES;
constexpr int MLP_HIDDEN = 16;
constexpr int MLP_OUTPUTS = 2;
constexpr int MLP_PARAMS = MLP_HIDDEN * MLP_INPUTS + MLP_HIDDEN + MLP_OUTPUTS * MLP_HIDDEN + MLP_OUTPUTS;  // 242
constexpr uint32_t MLP_INIT_SEED = 0x5EED5EEDu;  // everyone starts from the same weights
constexpr float MLP_LEARNING_RATE = 0.05f;

struct Mlp {
    float w[MLP_PARAMS];

    void init(uint32_t seed);
    void predict(const int32_t features[FACE_FEATURES], float& x, float& y) const;
    // One stochastic gradient step on squared error. Returns the error before the step.
    float train(const int32_t features[FACE_FEATURES], int32_t target_x, int32_t target_y, float rate);
};

// ======================================================================================
// Raw pointer samples, kept only on the hub that recorded them
// ======================================================================================

constexpr int MAX_POINTER_SAMPLES = 2048;  // ~9 people's 9-dot calibrations per hub

struct PointerSample {
    uint16_t user;
    uint16_t user_epoch;  // the user's deletion counter when recorded (low 16 bits)
    int16_t features[FACE_FEATURES];
    int16_t target_x;
    int16_t target_y;
};

class SampleStore {
public:
    virtual ~SampleStore() = default;
    virtual int count() = 0;
    virtual bool read(int index, PointerSample& out) = 0;
    virtual bool append(const PointerSample& sample) = 0;  // false when full
    // Removes every sample for which dead(context, sample) is true. Returns how many.
    virtual int remove_if(bool (*dead)(void* context, const PointerSample& sample), void* context) = 0;
};

template <int CAPACITY>
class MemorySampleStore : public SampleStore {
public:
    int count() override { return count_; }
    bool read(int index, PointerSample& out) override {
        if (index < 0 || index >= count_) {
            return false;
        }
        out = items_[index];
        return true;
    }
    bool append(const PointerSample& sample) override {
        if (count_ >= CAPACITY) {
            return false;
        }
        items_[count_++] = sample;
        return true;
    }
    int remove_if(bool (*dead)(void*, const PointerSample&), void* context) override {
        int kept = 0;
        for (int i = 0; i < count_; i++) {
            if (!dead(context, items_[i])) {
                items_[kept++] = items_[i];
            }
        }
        int removed = count_ - kept;
        count_ = kept;
        return removed;
    }
    void wipe() { count_ = 0; }

private:
    PointerSample items_[CAPACITY];
    int count_ = 0;
};

// ======================================================================================
// The replicated log and the state it builds
// ======================================================================================

enum class LogKind : uint8_t {
    Noop = 0,         // a new leader's first entry (lets it commit older entries safely)
    RoundStart = 1,   // round `round` trains from model `base_crc` (0 = fresh weights)
    ModelCommit = 2,  // round `round` produced model `model_crc` from `samples` samples
};

struct LogEntry {
    uint32_t term;
    uint8_t kind;  // LogKind
    uint32_t round;
    uint32_t base_crc;
    uint32_t model_crc;  // 0 = no model
    uint32_t samples;
    uint32_t epoch_sum;  // deletion counters the round respects
};
constexpr size_t LOG_ENTRY_BYTES = 25;

// What applying the committed log gives (besides the model's weights).
struct RoundState {
    uint32_t round;      // latest round started
    uint8_t open;        // 1 = started, no model committed for it yet
    uint32_t base_crc;   // the open round's starting model
    uint32_t epoch_sum;  // of the open round (or of the current model)
    uint32_t model_crc;  // current model, 0 = none yet
    uint32_t model_round;
    uint32_t model_samples;
};
constexpr size_t ROUND_STATE_BYTES = 25;

// A model as it travels and is stored: header + weights (floats as their 32-bit patterns).
struct ModelBlob {
    uint32_t round;
    uint32_t samples;
    uint32_t epoch_sum;
    Mlp mlp;
};
constexpr size_t MODEL_BLOB_BYTES = 12 + 4 * MLP_PARAMS;  // 980
size_t encode_model(const ModelBlob& blob, uint8_t* out, size_t capacity);
bool decode_model(const uint8_t* data, size_t length, ModelBlob& out);
uint32_t model_crc(const ModelBlob& blob);

constexpr int RAFT_MAX_LOG = 32;  // entries after the snapshot; older ones are compacted away

// Raft's persistent state: written to flash before any reply that depends on it.
struct RaftDurable {
    uint32_t term;
    int8_t voted_for;  // -1 = nobody this term
    uint32_t snapshot_index;
    uint32_t snapshot_term;
    RoundState snapshot_state;
    int log_count;
    LogEntry log[RAFT_MAX_LOG];  // indices snapshot_index + 1 ...
};

// Flash (ESP32) or RAM (simulator): the durable Raft state and the current model.
class RoundStore {
public:
    virtual ~RoundStore() = default;
    virtual size_t load(int which, uint8_t* out, size_t capacity) = 0;  // 0 if missing
    virtual bool save(int which, const uint8_t* data, size_t length) = 0;
    static constexpr int DURABLE = 0;
    static constexpr int MODEL = 1;
    static constexpr int PENDING = 2;  // a model the log refers to but that isn't applied yet
    static constexpr int RECORDS = 3;
};

template <int CAPACITY>
class MemoryRoundStore : public RoundStore {
public:
    size_t load(int which, uint8_t* out, size_t capacity) override {
        if (which < 0 || which >= RECORDS || length_[which] == 0 || length_[which] > capacity) {
            return 0;
        }
        for (size_t i = 0; i < length_[which]; i++) {
            out[i] = data_[which][i];
        }
        return length_[which];
    }
    bool save(int which, const uint8_t* data, size_t length) override {
        if (which < 0 || which >= RECORDS || length > CAPACITY) {
            return false;
        }
        for (size_t i = 0; i < length; i++) {
            data_[which][i] = data[i];
        }
        length_[which] = length;
        saves++;
        return true;
    }
    void wipe() { length_[0] = length_[1] = length_[2] = 0; }
    uint32_t saves = 0;

private:
    uint8_t data_[RECORDS][CAPACITY];
    size_t length_[RECORDS] = {0, 0, 0};
};

constexpr size_t RAFT_DURABLE_BYTES = 4 + 1 + 4 + 4 + ROUND_STATE_BYTES + 1 + RAFT_MAX_LOG * LOG_ENTRY_BYTES;  // 839
constexpr size_t ROUND_STORE_BYTES = 1024;  // fits both records
static_assert(RAFT_DURABLE_BYTES <= ROUND_STORE_BYTES && MODEL_BLOB_BYTES <= ROUND_STORE_BYTES, "store too small");

// ======================================================================================
// Packets (same radio, same [magic][type][sender] start as sync.h; types 6-12; CRC32 at the end)
// ======================================================================================

enum class RoundPacket : uint8_t {
    VoteRequest = 6,  // candidate -> all: term, last log index, last log term
    Vote = 7,         // -> candidate: term, granted
    Append = 8,       // leader -> one follower (or all, for heartbeats): Raft AppendEntries
    AppendReply = 9,  // follower -> leader: result, plus its round update and model error
    BlobRequest = 10, // "send me these chunks of model <crc>"
    BlobChunk = 11,   // one piece of a model; anyone who needs it may use it
    Snapshot = 12,    // leader -> follower that is behind the compacted log: the state to adopt
};
constexpr uint8_t TARGET_ALL = 0xFF;
constexpr int RAFT_ENTRIES_PER_PACKET = 4;
constexpr size_t BLOB_CHUNK_DATA = 200;
constexpr int BLOB_CHUNKS = int((MODEL_BLOB_BYTES + BLOB_CHUNK_DATA - 1) / BLOB_CHUNK_DATA);  // 5

bool is_round_packet(const uint8_t* data, size_t length);

// ======================================================================================
// Timing and round policy
// ======================================================================================

constexpr uint32_t RAFT_HEARTBEAT_MS = 250;
constexpr uint32_t RAFT_ELECTION_MIN_MS = 1000;  // random in [min, max): breaks ties between candidates
constexpr uint32_t RAFT_ELECTION_MAX_MS = 2000;
constexpr uint32_t RAFT_VOTE_RETRY_MS = 300;
constexpr uint32_t MEMBER_ONLINE_MS = 1500;      // leader heard this member this recently
constexpr uint32_t ROUND_COLLECT_MS = 4000;      // leader waits at most this long for updates
constexpr uint32_t ROUND_GAP_MS = 200;
constexpr int ROUNDS_PER_CHANGE = 8;             // rounds run after new samples or a deletion
constexpr int LOCAL_EPOCHS = 5;                  // passes over the hub's own samples per round
constexpr int MIN_TRAIN_SAMPLES = 10;
constexpr int TRAIN_STEPS_PER_TICK = 128;        // keeps one tick short on the ESP32
constexpr uint32_t BLOB_RETRY_MS = 300;
constexpr int BLOB_MAX_RETRIES = 6;
constexpr uint32_t SUPERSEDE_AFTER_MS = 3000;   // new leader: give up on a model lost with the old one

enum class Role : uint8_t { Follower = 0, Candidate = 1, Leader = 2 };

struct RoundStatus {
    Role role;
    uint32_t term;
    int leader;              // -1 = unknown
    uint32_t commit_index;
    uint32_t last_index;
    RoundState state;
    bool training;
    bool model_ready;        // a model exists and no known deletion is newer than it
    int own_samples;
    int own_rmse;            // current model's error on this hub's samples, x1000 of the screen; -1 = n/a
    int mesh_rmse;           // leader only: weighted over members' reports; -1 = n/a
    uint8_t members;
    uint8_t online;          // leader: members heard recently; others: the leader
    uint32_t elections;      // started by this hub
    uint32_t rounds_committed;
    uint32_t blob_bytes_sent;
};

struct RoundStats {
    uint32_t packets_sent;
    uint32_t packets_received;
    uint32_t packets_rejected;  // bad CRC, wrong size, not a member
    uint32_t elections;
    uint32_t rounds_committed;
    uint32_t blob_bytes_sent;
    uint32_t updates_trained;
};

class RoundEngine {
public:
    using SendFunction = void (*)(void* context, const uint8_t* data, size_t length);
    // Optional observers (the simulator checks Raft's safety with them).
    using CommitObserver = void (*)(void* context, int device, uint32_t index, const LogEntry& entry);
    using LeaderObserver = void (*)(void* context, int device, uint32_t term);

    // members: bit i = device i takes part. A hub outside the members stays idle.
    void begin(uint8_t device, uint8_t members, Replica* replica, SampleStore* samples, RoundStore* store,
               SendFunction send, void* context, uint32_t now_ms);
    void set_observers(CommitObserver on_commit, LeaderObserver on_leader, void* context);
    void tick(uint32_t now_ms);
    void on_packet(const uint8_t* data, size_t length, uint32_t now_ms);

    // --- hub side (call with the hub state locked) --------------------------------------
    Result add_sample(uint16_t user, const int32_t features[FACE_FEATURES], int32_t target_x, int32_t target_y);
    void request_rounds();     // run rounds soon (new samples, or someone asked)
    int purge_dead_samples();  // after a deletion: drop samples of deleted users
    // The model to predict with. Changes only when a new model is applied (version goes up).
    bool model_ready() const;
    uint32_t model_version() const { return model_version_; }
    uint32_t model_round() const { return model_held_crc_ != 0 ? model_.round : 0; }  // 0 = no model held
    const ModelBlob& model() const { return model_; }

    RoundStatus status(uint32_t now_ms) const;
    const RoundStats& stats() const { return stats_; }
    bool is_member() const { return (members_ >> device_) & 1u; }

private:
    // --- Raft ----------------------------------------------------------------------------
    uint32_t last_index() const { return durable_.snapshot_index + uint32_t(durable_.log_count); }
    uint32_t term_at(uint32_t index) const;  // 0 if unknown
    const LogEntry* entry_at(uint32_t index) const;
    int majority() const;
    void persist();
    void become_follower(uint32_t term, int leader, uint32_t now_ms);
    void start_pre_vote(uint32_t now_ms);
    void start_election(uint32_t now_ms);
    void become_leader(uint32_t now_ms);
    void reset_election_timer(uint32_t now_ms);
    bool append_local(const LogEntry& entry);
    void compact();
    void advance_commit();
    void apply_committed(uint32_t now_ms);
    uint32_t durable_match() const;  // highest index we could vouch for (we hold every model it needs)
    bool have_blob(uint32_t crc) const;
    bool find_blob(uint32_t crc, ModelBlob& out) const;

    void send_vote_request(bool pre);
    void send_append(uint8_t target, uint32_t now_ms);
    void send_snapshot(uint8_t target);
    void send_reply(uint8_t leader, bool success, uint32_t match);
    void on_vote_request(const uint8_t* p, uint8_t sender, uint32_t now_ms);
    void on_vote(const uint8_t* p, uint8_t sender, uint32_t now_ms);
    void on_append(const uint8_t* p, size_t length, uint8_t sender, uint32_t now_ms);
    void on_snapshot(const uint8_t* p, uint8_t sender, uint32_t now_ms);
    void on_append_reply(const uint8_t* p, uint8_t sender, uint32_t now_ms);
    void on_blob_request(const uint8_t* p, uint8_t sender);
    void on_blob_chunk(const uint8_t* p, size_t length, uint32_t now_ms);

    // --- rounds --------------------------------------------------------------------------
    void leader_rounds(uint32_t now_ms);
    bool log_round_open(uint32_t& round) const;  // latest round in the log has no model yet
    void collect_updates(uint32_t now_ms);
    void finish_round(uint32_t now_ms);
    void train_step(uint32_t now_ms);
    void evaluate_step();
    void blob_transfers(uint32_t now_ms);
    void want_blob(uint32_t crc, uint8_t source, uint32_t now_ms);
    void blob_arrived(const ModelBlob& blob, uint32_t crc, uint32_t now_ms);
    bool blob_needed(uint32_t crc) const;
    bool replaced_later(uint32_t index) const;
    void keep_pending(const ModelBlob& blob, uint32_t crc);  // pending_ = blob, saved to flash
    bool sample_dead(const PointerSample& sample) const;
    static bool sample_dead_thunk(void* context, const PointerSample& sample);
    void send_packet(uint8_t* buffer, size_t length);
    uint32_t random_below(uint32_t limit);

    uint8_t device_ = 0;
    uint8_t members_ = 0;
    Replica* replica_ = nullptr;
    SampleStore* samples_ = nullptr;
    RoundStore* store_ = nullptr;
    SendFunction send_ = nullptr;
    void* context_ = nullptr;
    CommitObserver on_commit_ = nullptr;
    LeaderObserver on_leader_ = nullptr;
    void* observer_context_ = nullptr;
    uint32_t random_state_ = 1;

    RaftDurable durable_ = {};
    Role role_ = Role::Follower;
    int leader_ = -1;
    uint32_t commit_index_ = 0;
    uint32_t applied_index_ = 0;
    uint32_t election_deadline_ms_ = 0;
    uint32_t last_vote_request_ms_ = 0;
    uint8_t votes_ = 0;
    uint32_t last_leader_contact_ms_ = 0;
    // PreVote (Raft thesis 9.6): ask "would you vote for me?" before raising the term, so a hub
    // that can't hear the leader (out of range) can't push everyone into needless elections.
    bool pre_voting_ = false;
    uint8_t pre_votes_ = 0;
    uint32_t became_leader_ms_ = 0;

    // leader only
    uint32_t next_index_[MAX_DEVICES] = {};
    uint32_t match_index_[MAX_DEVICES] = {};
    uint32_t last_heard_ms_[MAX_DEVICES] = {};
    uint32_t last_append_ms_ = 0;
    struct MemberReport {
        uint32_t round;
        uint32_t crc;
        uint32_t samples;
        int rmse;
        int rmse_samples;
    };
    MemberReport reports_[MAX_DEVICES] = {};
    int rounds_wanted_ = 0;
    uint32_t round_end_ms_ = 0;
    uint32_t collect_round_ = 0;
    uint32_t collect_start_ms_ = 0;
    uint8_t collected_ = 0;  // members whose update for collect_round_ is in the sum (or had none)
    double sum_[MLP_PARAMS] = {};
    uint32_t sum_samples_ = 0;

    // applied state
    RoundState state_ = {};
    ModelBlob model_ = {};
    uint32_t model_held_crc_ = 0;  // crc of model_, 0 = we hold no model
    uint32_t model_version_ = 0;

    // models in flight
    ModelBlob pending_ = {};  // a committed-but-not-applied model this hub received
    uint32_t pending_crc_ = 0;
    ModelBlob update_ = {};   // this hub's own update for update_round_
    uint32_t update_crc_ = 0;
    uint32_t update_round_ = 0;
    uint32_t update_samples_ = 0;
    bool update_ready_ = false;
    bool wants_rounds_ = false;  // follower: has new samples the model hasn't seen
    uint32_t seen_epoch_sum_ = 0;  // deletion counters last checked against our samples

    // training (spread over ticks)
    bool training_ = false;
    uint32_t training_round_ = 0;
    Mlp training_mlp_ = {};
    int train_count_ = 0;
    int train_step_ = 0;
    int train_total_ = 0;
    int train_stride_ = 1;
    int train_offset_ = 0;

    // evaluation of the current model on our samples (spread over ticks)
    bool evaluating_ = false;
    int eval_next_ = 0;
    double eval_sum_ = 0;
    int eval_count_ = 0;
    int own_rmse_ = -1;
    int own_rmse_samples_ = 0;

    // one incoming model transfer at a time
    struct Incoming {
        bool active;
        uint32_t crc;
        uint8_t source;
        uint8_t received;  // chunk mask
        uint32_t last_progress_ms;
        int retries;
        uint8_t bytes[MODEL_BLOB_BYTES];
    };
    Incoming incoming_ = {};
    // chunks other hubs asked us for
    struct OutgoingBlob {
        uint32_t crc;
        uint8_t mask;
    };
    OutgoingBlob outgoing_[2] = {};

    RoundStats stats_ = {};
    uint8_t buffer_[256];
    uint8_t blob_buffer_[MODEL_BLOB_BYTES];
    uint8_t durable_buffer_[RAFT_DURABLE_BYTES];
};

}  // namespace meshstate
