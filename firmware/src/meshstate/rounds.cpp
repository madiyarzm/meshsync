#include "rounds.h"

#include <cmath>
#include <cstring>

namespace meshstate {

namespace {

int count_bits(uint32_t value) {
    int count = 0;
    while (value != 0) {
        count += int(value & 1u);
        value >>= 1;
    }
    return count;
}

void write_float(uint8_t*& out, float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    write_u32(out, bits);
}

float read_float(const uint8_t*& in) {
    uint32_t bits = read_u32(in);
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

void write_entry(uint8_t*& out, const LogEntry& entry) {
    write_u32(out, entry.term);
    write_u8(out, entry.kind);
    write_u32(out, entry.round);
    write_u32(out, entry.base_crc);
    write_u32(out, entry.model_crc);
    write_u32(out, entry.samples);
    write_u32(out, entry.epoch_sum);
}

LogEntry read_entry(const uint8_t*& in) {
    LogEntry entry;
    entry.term = read_u32(in);
    entry.kind = read_u8(in);
    entry.round = read_u32(in);
    entry.base_crc = read_u32(in);
    entry.model_crc = read_u32(in);
    entry.samples = read_u32(in);
    entry.epoch_sum = read_u32(in);
    return entry;
}

void write_state(uint8_t*& out, const RoundState& state) {
    write_u32(out, state.round);
    write_u8(out, state.open);
    write_u32(out, state.base_crc);
    write_u32(out, state.epoch_sum);
    write_u32(out, state.model_crc);
    write_u32(out, state.model_round);
    write_u32(out, state.model_samples);
}

RoundState read_state(const uint8_t*& in) {
    RoundState state;
    state.round = read_u32(in);
    state.open = read_u8(in);
    state.base_crc = read_u32(in);
    state.epoch_sum = read_u32(in);
    state.model_crc = read_u32(in);
    state.model_round = read_u32(in);
    state.model_samples = read_u32(in);
    return state;
}

// Weight layout: W1[h][i], b1[h], W2[o][h], b2[o].
constexpr int B1 = MLP_HIDDEN * MLP_INPUTS;
constexpr int W2 = B1 + MLP_HIDDEN;
constexpr int B2 = W2 + MLP_OUTPUTS * MLP_HIDDEN;

uint32_t xorshift(uint32_t& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

// Packet sizes before the 4-byte CRC.
constexpr size_t VOTE_REQUEST_BYTES = 3 + 12 + 1;  // + 1: pre-vote flag
constexpr size_t VOTE_BYTES = 3 + 1 + 4 + 1 + 1;
constexpr size_t APPEND_HEADER_BYTES = 3 + 1 + 16 + 1;
constexpr size_t APPEND_REPLY_BYTES = 3 + 1 + 4 + 1 + 4 + 4 + 4 + 4 + 4 + 2 + 2 + 1;
constexpr size_t BLOB_REQUEST_BYTES = 3 + 1 + 4 + 1;
constexpr size_t BLOB_CHUNK_HEADER_BYTES = 3 + 4 + 1 + 1 + 1;
constexpr size_t SNAPSHOT_BYTES = 3 + 1 + 12 + ROUND_STATE_BYTES;
constexpr size_t PACKET_CRC_BYTES = 4;

}  // namespace

// ======================================================================================
// MLP
// ======================================================================================

void Mlp::init(uint32_t seed) {
    uint32_t state = seed == 0 ? 1 : seed;
    // Uniform in [-limit, limit] with limit = sqrt(6 / (fan_in + fan_out)) (Glorot).
    const float limit1 = std::sqrt(6.0f / float(MLP_INPUTS + MLP_HIDDEN));
    const float limit2 = std::sqrt(6.0f / float(MLP_HIDDEN + MLP_OUTPUTS));
    for (int k = 0; k < MLP_PARAMS; k++) {
        float unit = float(xorshift(state) >> 8) / float(1u << 24) * 2.0f - 1.0f;  // -1..1
        if (k < B1) {
            w[k] = unit * limit1;
        } else if (k < W2) {
            w[k] = 0.0f;
        } else if (k < B2) {
            w[k] = unit * limit2;
        } else {
            w[k] = 0.5f;  // start in the middle of the screen
        }
    }
}

void Mlp::predict(const int32_t features[FACE_FEATURES], float& x, float& y) const {
    float hidden[MLP_HIDDEN];
    for (int h = 0; h < MLP_HIDDEN; h++) {
        float sum = w[B1 + h];
        for (int i = 0; i < MLP_INPUTS; i++) {
            sum += w[h * MLP_INPUTS + i] * (float(features[i]) * 0.001f);
        }
        hidden[h] = std::tanh(sum);
    }
    float out[MLP_OUTPUTS];
    for (int o = 0; o < MLP_OUTPUTS; o++) {
        float sum = w[B2 + o];
        for (int h = 0; h < MLP_HIDDEN; h++) {
            sum += w[W2 + o * MLP_HIDDEN + h] * hidden[h];
        }
        out[o] = sum;
    }
    x = out[0];
    y = out[1];
}

float Mlp::train(const int32_t features[FACE_FEATURES], int32_t target_x, int32_t target_y, float rate) {
    float input[MLP_INPUTS];
    for (int i = 0; i < MLP_INPUTS; i++) {
        input[i] = float(features[i]) * 0.001f;
    }
    float hidden[MLP_HIDDEN];
    for (int h = 0; h < MLP_HIDDEN; h++) {
        float sum = w[B1 + h];
        for (int i = 0; i < MLP_INPUTS; i++) {
            sum += w[h * MLP_INPUTS + i] * input[i];
        }
        hidden[h] = std::tanh(sum);
    }
    const float target[MLP_OUTPUTS] = {float(target_x) * 0.001f, float(target_y) * 0.001f};
    float error[MLP_OUTPUTS];
    float loss = 0.0f;
    for (int o = 0; o < MLP_OUTPUTS; o++) {
        float sum = w[B2 + o];
        for (int h = 0; h < MLP_HIDDEN; h++) {
            sum += w[W2 + o * MLP_HIDDEN + h] * hidden[h];
        }
        error[o] = sum - target[o];
        loss += error[o] * error[o];
    }
    // Backward pass (gradient of 0.5 * squared error), then one step.
    for (int h = 0; h < MLP_HIDDEN; h++) {
        float back = 0.0f;
        for (int o = 0; o < MLP_OUTPUTS; o++) {
            back += error[o] * w[W2 + o * MLP_HIDDEN + h];
        }
        back *= 1.0f - hidden[h] * hidden[h];  // tanh'
        for (int i = 0; i < MLP_INPUTS; i++) {
            w[h * MLP_INPUTS + i] -= rate * back * input[i];
        }
        w[B1 + h] -= rate * back;
    }
    for (int o = 0; o < MLP_OUTPUTS; o++) {
        for (int h = 0; h < MLP_HIDDEN; h++) {
            w[W2 + o * MLP_HIDDEN + h] -= rate * error[o] * hidden[h];
        }
        w[B2 + o] -= rate * error[o];
    }
    return loss;
}

size_t encode_model(const ModelBlob& blob, uint8_t* out, size_t capacity) {
    if (capacity < MODEL_BLOB_BYTES) {
        return 0;
    }
    uint8_t* p = out;
    write_u32(p, blob.round);
    write_u32(p, blob.samples);
    write_u32(p, blob.epoch_sum);
    for (int k = 0; k < MLP_PARAMS; k++) {
        write_float(p, blob.mlp.w[k]);
    }
    return MODEL_BLOB_BYTES;
}

bool decode_model(const uint8_t* data, size_t length, ModelBlob& out) {
    if (length != MODEL_BLOB_BYTES) {
        return false;
    }
    const uint8_t* p = data;
    out.round = read_u32(p);
    out.samples = read_u32(p);
    out.epoch_sum = read_u32(p);
    for (int k = 0; k < MLP_PARAMS; k++) {
        float value = read_float(p);
        if (!std::isfinite(value) || std::fabs(value) > 1e6f) {
            return false;  // never install a broken network
        }
        out.mlp.w[k] = value;
    }
    return true;
}

uint32_t model_crc(const ModelBlob& blob) {
    uint8_t bytes[MODEL_BLOB_BYTES];
    encode_model(blob, bytes, sizeof(bytes));
    uint32_t crc = crc32(bytes, sizeof(bytes));
    return crc == 0 ? 1 : crc;  // 0 means "no model"
}

bool is_round_packet(const uint8_t* data, size_t length) {
    return data != nullptr && length >= 3 + PACKET_CRC_BYTES && data[0] == PACKET_MAGIC &&
           data[1] >= uint8_t(RoundPacket::VoteRequest) && data[1] <= uint8_t(RoundPacket::Snapshot);
}

// ======================================================================================
// Setup and persistence
// ======================================================================================

void RoundEngine::begin(uint8_t device, uint8_t members, Replica* replica, SampleStore* samples, RoundStore* store,
                        SendFunction send, void* context, uint32_t now_ms) {
    device_ = device;
    members_ = members;
    replica_ = replica;
    samples_ = samples;
    store_ = store;
    send_ = send;
    context_ = context;
    random_state_ = 0x9E3779B9u ^ (uint32_t(device) * 7919u + now_ms + 1u);

    durable_ = {};
    durable_.voted_for = -1;
    size_t length = store_ != nullptr ? store_->load(RoundStore::DURABLE, durable_buffer_, sizeof(durable_buffer_)) : 0;
    if (length == RAFT_DURABLE_BYTES) {
        const uint8_t* p = durable_buffer_;
        durable_.term = read_u32(p);
        durable_.voted_for = int8_t(read_u8(p));
        durable_.snapshot_index = read_u32(p);
        durable_.snapshot_term = read_u32(p);
        durable_.snapshot_state = read_state(p);
        int count = read_u8(p);
        durable_.log_count = count <= RAFT_MAX_LOG ? count : 0;
        for (int i = 0; i < RAFT_MAX_LOG; i++) {
            durable_.log[i] = read_entry(p);
        }
    }
    state_ = durable_.snapshot_state;
    commit_index_ = durable_.snapshot_index;
    applied_index_ = durable_.snapshot_index;

    model_ = {};
    model_held_crc_ = 0;
    if (store_ != nullptr && store_->load(RoundStore::MODEL, blob_buffer_, sizeof(blob_buffer_)) == MODEL_BLOB_BYTES &&
        decode_model(blob_buffer_, MODEL_BLOB_BYTES, model_)) {
        model_held_crc_ = crc32(blob_buffer_, MODEL_BLOB_BYTES);
        if (model_held_crc_ == 0) {
            model_held_crc_ = 1;
        }
    }
    model_version_++;
    pending_crc_ = 0;
    if (store_ != nullptr && store_->load(RoundStore::PENDING, blob_buffer_, sizeof(blob_buffer_)) == MODEL_BLOB_BYTES &&
        decode_model(blob_buffer_, MODEL_BLOB_BYTES, pending_)) {
        pending_crc_ = crc32(blob_buffer_, MODEL_BLOB_BYTES);
        if (pending_crc_ == 0) {
            pending_crc_ = 1;
        }
    }

    role_ = Role::Follower;
    leader_ = -1;
    votes_ = 0;
    last_leader_contact_ms_ = 0;
    last_append_ms_ = 0;
    for (int i = 0; i < MAX_DEVICES; i++) {
        next_index_[i] = 0;
        match_index_[i] = 0;
        last_heard_ms_[i] = 0;
        reports_[i] = {};
    }
    rounds_wanted_ = 0;
    round_end_ms_ = now_ms;
    collect_round_ = 0;
    update_ready_ = false;
    update_round_ = 0;
    update_crc_ = 0;
    update_samples_ = 0;
    wants_rounds_ = samples_ != nullptr && samples_->count() > 0;  // a restarted hub may have new data
    training_ = false;
    evaluating_ = model_held_crc_ != 0;
    eval_next_ = 0;
    eval_sum_ = 0;
    eval_count_ = 0;
    own_rmse_ = -1;
    own_rmse_samples_ = 0;
    incoming_.active = false;
    outgoing_[0] = {};
    outgoing_[1] = {};
    stats_ = {};
    seen_epoch_sum_ = 0;  // check our samples on the first tick
    reset_election_timer(now_ms);
}

void RoundEngine::set_observers(CommitObserver on_commit, LeaderObserver on_leader, void* context) {
    on_commit_ = on_commit;
    on_leader_ = on_leader;
    observer_context_ = context;
}

void RoundEngine::persist() {
    if (store_ == nullptr) {
        return;
    }
    uint8_t* p = durable_buffer_;
    write_u32(p, durable_.term);
    write_u8(p, uint8_t(durable_.voted_for));
    write_u32(p, durable_.snapshot_index);
    write_u32(p, durable_.snapshot_term);
    write_state(p, durable_.snapshot_state);
    write_u8(p, uint8_t(durable_.log_count));
    for (int i = 0; i < RAFT_MAX_LOG; i++) {
        write_entry(p, durable_.log[i]);
    }
    store_->save(RoundStore::DURABLE, durable_buffer_, RAFT_DURABLE_BYTES);
}

uint32_t RoundEngine::random_below(uint32_t limit) {
    return limit == 0 ? 0 : xorshift(random_state_) % limit;
}

uint32_t RoundEngine::term_at(uint32_t index) const {
    if (index == durable_.snapshot_index) {
        return durable_.snapshot_term;
    }
    const LogEntry* entry = entry_at(index);
    return entry != nullptr ? entry->term : 0;
}

const LogEntry* RoundEngine::entry_at(uint32_t index) const {
    if (index <= durable_.snapshot_index || index > last_index()) {
        return nullptr;
    }
    return &durable_.log[index - durable_.snapshot_index - 1];
}

int RoundEngine::majority() const {
    return count_bits(members_) / 2 + 1;
}

void RoundEngine::reset_election_timer(uint32_t now_ms) {
    election_deadline_ms_ = now_ms + RAFT_ELECTION_MIN_MS + random_below(RAFT_ELECTION_MAX_MS - RAFT_ELECTION_MIN_MS);
}

// ======================================================================================
// Raft: roles
// ======================================================================================

void RoundEngine::become_follower(uint32_t term, int leader, uint32_t now_ms) {
    if (term > durable_.term) {
        durable_.term = term;
        durable_.voted_for = -1;
        persist();
        leader_ = -1;  // a newer term: its leader isn't known yet
    }
    role_ = Role::Follower;
    collect_round_ = 0;
    if (leader >= 0) {
        pre_voting_ = false;
        leader_ = leader;
        last_leader_contact_ms_ = now_ms;
        reset_election_timer(now_ms);
    }
}

void RoundEngine::start_pre_vote(uint32_t now_ms) {
    pre_voting_ = true;
    pre_votes_ = uint8_t(1u << device_);
    reset_election_timer(now_ms);
    if (count_bits(pre_votes_) >= majority()) {
        pre_voting_ = false;
        start_election(now_ms);  // a cluster of one
        return;
    }
    send_vote_request(true);
    last_vote_request_ms_ = now_ms;
}

void RoundEngine::start_election(uint32_t now_ms) {
    role_ = Role::Candidate;
    durable_.term++;
    durable_.voted_for = int8_t(device_);
    persist();
    votes_ = uint8_t(1u << device_);
    leader_ = -1;
    stats_.elections++;
    reset_election_timer(now_ms);
    if (count_bits(votes_) >= majority()) {
        become_leader(now_ms);  // a cluster of one
        return;
    }
    send_vote_request(false);
    last_vote_request_ms_ = now_ms;
}

void RoundEngine::become_leader(uint32_t now_ms) {
    role_ = Role::Leader;
    leader_ = device_;
    pre_voting_ = false;
    became_leader_ms_ = now_ms;
    for (int m = 0; m < MAX_DEVICES; m++) {
        next_index_[m] = last_index() + 1;
        match_index_[m] = 0;
        last_heard_ms_[m] = 0;
        reports_[m] = {};
    }
    collect_round_ = 0;
    round_end_ms_ = now_ms;
    if (on_leader_ != nullptr) {
        on_leader_(observer_context_, device_, durable_.term);
    }
    // Raft: a new leader commits an entry of its own term; that also commits older entries.
    LogEntry noop = {durable_.term, uint8_t(LogKind::Noop), 0, 0, 0, 0, 0};
    append_local(noop);
    last_append_ms_ = now_ms - RAFT_HEARTBEAT_MS;  // announce right away
}

bool RoundEngine::append_local(const LogEntry& entry) {
    if (durable_.log_count >= RAFT_MAX_LOG) {
        compact();
    }
    if (durable_.log_count >= RAFT_MAX_LOG) {
        return false;  // nothing applied yet to compact: try again later
    }
    durable_.log[durable_.log_count++] = entry;
    persist();
    return true;
}

// Entries that are applied are folded into the snapshot (the state + the current model).
void RoundEngine::compact() {
    if (applied_index_ <= durable_.snapshot_index) {
        return;
    }
    uint32_t drop = applied_index_ - durable_.snapshot_index;
    durable_.snapshot_term = term_at(applied_index_);
    durable_.snapshot_state = state_;
    durable_.snapshot_index = applied_index_;
    int remaining = durable_.log_count - int(drop);
    for (int i = 0; i < remaining; i++) {
        durable_.log[i] = durable_.log[i + int(drop)];
    }
    for (int i = remaining; i < RAFT_MAX_LOG; i++) {
        durable_.log[i] = {};
    }
    durable_.log_count = remaining;
    persist();
}

bool RoundEngine::find_blob(uint32_t crc, ModelBlob& out) const {
    if (crc == 0) {
        return false;
    }
    if (model_held_crc_ == crc) {
        out = model_;
        return true;
    }
    if (pending_crc_ == crc) {
        out = pending_;
        return true;
    }
    if (update_ready_ && update_crc_ == crc) {
        out = update_;
        return true;
    }
    return false;
}

bool RoundEngine::have_blob(uint32_t crc) const {
    return crc == 0 || model_held_crc_ == crc || pending_crc_ == crc || (update_ready_ && update_crc_ == crc);
}

// A follower vouches for an entry (counts toward the majority) only if it holds every model the
// entries up to it refer to. So "committed" also means "a majority of hubs hold the model".
// Entries already committed don't need vouching (and their models may be gone by now).
uint32_t RoundEngine::durable_match() const {
    uint32_t from = (applied_index_ > commit_index_ ? applied_index_ : commit_index_) + 1;
    for (uint32_t index = from; index <= last_index(); index++) {
        const LogEntry* entry = entry_at(index);
        if (entry != nullptr && entry->kind == uint8_t(LogKind::ModelCommit) && !have_blob(entry->model_crc) &&
            !replaced_later(index)) {
            return index - 1;
        }
    }
    return last_index();
}

// A model entry followed by a later one is never installed (see apply_committed), so its model
// isn't needed: that's how a leader gets past a model that was lost with an old leader.
bool RoundEngine::replaced_later(uint32_t index) const {
    for (uint32_t later = index + 1; later <= last_index(); later++) {
        const LogEntry* next = entry_at(later);
        if (next != nullptr && next->kind == uint8_t(LogKind::ModelCommit)) {
            return true;
        }
    }
    return false;
}

void RoundEngine::advance_commit() {
    for (uint32_t n = last_index(); n > commit_index_; n--) {
        if (term_at(n) != durable_.term) {
            break;  // only entries of the current term are counted directly (Raft, section 5.4.2)
        }
        int count = durable_match() >= n ? 1 : 0;
        for (int m = 0; m < MAX_DEVICES; m++) {
            if (m != device_ && ((members_ >> m) & 1u) && match_index_[m] >= n) {
                count++;
            }
        }
        if (count >= majority()) {
            commit_index_ = n;
            return;
        }
    }
}

void RoundEngine::apply_committed(uint32_t now_ms) {
    while (applied_index_ < commit_index_) {
        const LogEntry* entry = entry_at(applied_index_ + 1);
        if (entry == nullptr) {
            return;
        }
        if (entry->kind == uint8_t(LogKind::RoundStart)) {
            state_.round = entry->round;
            state_.open = 1;
            state_.base_crc = entry->base_crc;
            state_.epoch_sum = entry->epoch_sum;
        } else if (entry->kind == uint8_t(LogKind::ModelCommit)) {
            // Catching up: a model that a later committed entry replaces is skipped (hubs keep only
            // their current model, so older ones may no longer exist anywhere).
            bool replaced = false;
            for (uint32_t later = applied_index_ + 2; later <= commit_index_; later++) {
                const LogEntry* next = entry_at(later);
                if (next != nullptr && next->kind == uint8_t(LogKind::ModelCommit)) {
                    replaced = true;
                    break;
                }
            }
            if (!replaced && entry->model_crc != 0 && model_held_crc_ != entry->model_crc) {
                ModelBlob blob;
                if (!find_blob(entry->model_crc, blob)) {
                    want_blob(entry->model_crc, uint8_t(leader_ >= 0 ? leader_ : TARGET_ALL), now_ms);
                    return;  // apply once the model is here
                }
                model_ = blob;
                model_held_crc_ = entry->model_crc;
                if (store_ != nullptr) {
                    encode_model(model_, blob_buffer_, sizeof(blob_buffer_));
                    store_->save(RoundStore::MODEL, blob_buffer_, MODEL_BLOB_BYTES);
                }
                model_version_++;
                evaluating_ = true;
                eval_next_ = 0;
                eval_sum_ = 0;
                eval_count_ = 0;
            } else if (!replaced && entry->model_crc == 0 && model_held_crc_ != 0) {
                model_held_crc_ = 0;  // nobody had data (e.g. everyone was deleted): no model
                model_version_++;
                own_rmse_ = -1;
            }
            if (pending_crc_ == entry->model_crc) {
                pending_crc_ = 0;
            }
            state_.open = 0;
            state_.model_crc = entry->model_crc;
            state_.model_round = entry->round;
            state_.model_samples = entry->samples;
            state_.epoch_sum = entry->epoch_sum;
            stats_.rounds_committed++;
            round_end_ms_ = now_ms;
        }
        applied_index_++;
        if (on_commit_ != nullptr) {
            on_commit_(observer_context_, device_, applied_index_, *entry);
        }
    }
}

// ======================================================================================
// Raft: packets
// ======================================================================================

void RoundEngine::send_packet(uint8_t* buffer, size_t length) {
    uint8_t* p = buffer + length;
    write_u32(p, crc32(buffer, length));
    if (send_ != nullptr) {
        send_(context_, buffer, length + PACKET_CRC_BYTES);
    }
    stats_.packets_sent++;
}

void RoundEngine::send_vote_request(bool pre) {
    uint8_t* p = buffer_;
    write_u8(p, PACKET_MAGIC);
    write_u8(p, uint8_t(RoundPacket::VoteRequest));
    write_u8(p, device_);
    write_u32(p, pre ? durable_.term + 1 : durable_.term);  // a pre-vote asks about the next term
    write_u32(p, last_index());
    write_u32(p, term_at(last_index()));
    write_u8(p, pre ? 1 : 0);
    send_packet(buffer_, VOTE_REQUEST_BYTES);
}

void RoundEngine::send_append(uint8_t target, uint32_t now_ms) {
    (void)now_ms;
    uint32_t next = target == TARGET_ALL ? last_index() + 1 : next_index_[target];
    if (target != TARGET_ALL && next <= durable_.snapshot_index) {
        send_snapshot(target);  // what it needs was compacted away
        return;
    }
    uint32_t prev = next - 1;
    uint8_t count = 0;
    if (target != TARGET_ALL) {
        while (count < RAFT_ENTRIES_PER_PACKET && next + count <= last_index()) {
            count++;
        }
    }
    uint8_t* p = buffer_;
    write_u8(p, PACKET_MAGIC);
    write_u8(p, uint8_t(RoundPacket::Append));
    write_u8(p, device_);
    write_u8(p, target);
    write_u32(p, durable_.term);
    write_u32(p, prev);
    write_u32(p, term_at(prev));
    write_u32(p, commit_index_);
    write_u8(p, count);
    for (uint8_t i = 0; i < count; i++) {
        write_entry(p, *entry_at(next + i));
    }
    send_packet(buffer_, APPEND_HEADER_BYTES + size_t(count) * LOG_ENTRY_BYTES);
}

void RoundEngine::send_snapshot(uint8_t target) {
    uint8_t* p = buffer_;
    write_u8(p, PACKET_MAGIC);
    write_u8(p, uint8_t(RoundPacket::Snapshot));
    write_u8(p, device_);
    write_u8(p, target);
    write_u32(p, durable_.term);
    write_u32(p, durable_.snapshot_index);
    write_u32(p, durable_.snapshot_term);
    write_state(p, durable_.snapshot_state);
    send_packet(buffer_, SNAPSHOT_BYTES);
}

void RoundEngine::send_reply(uint8_t leader, bool success, uint32_t match) {
    uint32_t need = 0;
    uint32_t vouched = durable_match();
    if (vouched < last_index()) {
        const LogEntry* entry = entry_at(vouched + 1);
        need = entry != nullptr ? entry->model_crc : 0;
    }
    bool have_update = update_ready_ && update_round_ == state_.round;
    uint8_t* p = buffer_;
    write_u8(p, PACKET_MAGIC);
    write_u8(p, uint8_t(RoundPacket::AppendReply));
    write_u8(p, device_);
    write_u8(p, leader);
    write_u32(p, durable_.term);
    write_u8(p, success ? 1 : 0);
    write_u32(p, success && match > vouched ? vouched : match);
    write_u32(p, need);
    write_u32(p, have_update ? update_round_ : 0);
    write_u32(p, have_update ? update_crc_ : 0);
    write_u32(p, have_update ? update_samples_ : 0);
    write_u16(p, uint16_t(int16_t(own_rmse_)));
    write_u16(p, uint16_t(own_rmse_samples_ > 65535 ? 65535 : own_rmse_samples_));
    write_u8(p, wants_rounds_ ? 1 : 0);
    send_packet(buffer_, APPEND_REPLY_BYTES);
}

void RoundEngine::on_packet(const uint8_t* data, size_t length, uint32_t now_ms) {
    if (!is_round_packet(data, length) || !is_member()) {
        return;
    }
    const uint8_t* tail = data + length - PACKET_CRC_BYTES;
    if (read_u32(tail) != crc32(data, length - PACKET_CRC_BYTES)) {
        stats_.packets_rejected++;  // damaged: never act on it (a bad term or index breaks Raft)
        return;
    }
    uint8_t sender = data[2];
    if (sender >= MAX_DEVICES || sender == device_ || !((members_ >> sender) & 1u)) {
        stats_.packets_rejected++;
        return;
    }
    stats_.packets_received++;
    size_t body = length - PACKET_CRC_BYTES;
    const uint8_t* p = data + 3;
    switch (RoundPacket(data[1])) {
        case RoundPacket::VoteRequest:
            if (body == VOTE_REQUEST_BYTES) {
                on_vote_request(p, sender, now_ms);
                return;
            }
            break;
        case RoundPacket::Vote:
            if (body == VOTE_BYTES) {
                on_vote(p, sender, now_ms);
                return;
            }
            break;
        case RoundPacket::Append:
            if (body >= APPEND_HEADER_BYTES) {
                on_append(p, body, sender, now_ms);
                return;
            }
            break;
        case RoundPacket::AppendReply:
            if (body == APPEND_REPLY_BYTES) {
                on_append_reply(p, sender, now_ms);
                return;
            }
            break;
        case RoundPacket::BlobRequest:
            if (body == BLOB_REQUEST_BYTES) {
                on_blob_request(p, sender);
                return;
            }
            break;
        case RoundPacket::BlobChunk:
            if (body > BLOB_CHUNK_HEADER_BYTES) {
                on_blob_chunk(p, body, now_ms);
                return;
            }
            break;
        case RoundPacket::Snapshot:
            if (body == SNAPSHOT_BYTES) {
                on_snapshot(p, sender, now_ms);
                return;
            }
            break;
    }
    stats_.packets_rejected++;
}

void RoundEngine::on_vote_request(const uint8_t* p, uint8_t sender, uint32_t now_ms) {
    uint32_t term = read_u32(p);
    uint32_t their_last_index = read_u32(p);
    uint32_t their_last_term = read_u32(p);
    bool pre = read_u8(p) != 0;
    uint32_t my_last_term = term_at(last_index());
    bool up_to_date = their_last_term > my_last_term ||
                      (their_last_term == my_last_term && their_last_index >= last_index());
    bool granted = false;
    if (pre) {
        // Changes nothing here. "No" while we still hear a leader: then the asker is the one
        // who is cut off, and an election would only disturb a working cluster.
        bool leader_alive = role_ == Role::Leader ||
                            (leader_ >= 0 && now_ms - last_leader_contact_ms_ < RAFT_ELECTION_MIN_MS);
        granted = term > durable_.term && up_to_date && !leader_alive;
    } else {
        if (term > durable_.term) {
            become_follower(term, -1, now_ms);
        }
        if (term == durable_.term && (durable_.voted_for < 0 || durable_.voted_for == int8_t(sender)) &&
            up_to_date) {
            granted = true;
            durable_.voted_for = int8_t(sender);
            persist();
            reset_election_timer(now_ms);
        }
    }
    uint8_t* out = buffer_;
    write_u8(out, PACKET_MAGIC);
    write_u8(out, uint8_t(RoundPacket::Vote));
    write_u8(out, device_);
    write_u8(out, sender);
    write_u32(out, pre ? term : durable_.term);  // a pre-vote answer echoes the term asked about
    write_u8(out, granted ? 1 : 0);
    write_u8(out, pre ? 1 : 0);
    send_packet(buffer_, VOTE_BYTES);
}

void RoundEngine::on_vote(const uint8_t* p, uint8_t sender, uint32_t now_ms) {
    uint8_t target = read_u8(p);
    uint32_t term = read_u32(p);
    bool granted = read_u8(p) != 0;
    bool pre = read_u8(p) != 0;
    if (pre) {
        if (target == device_ && pre_voting_ && role_ != Role::Leader && term == durable_.term + 1 && granted) {
            pre_votes_ |= uint8_t(1u << sender);
            if (count_bits(pre_votes_) >= majority()) {
                pre_voting_ = false;
                start_election(now_ms);
            }
        }
        return;
    }
    if (term > durable_.term) {
        become_follower(term, -1, now_ms);
        return;
    }
    if (target != device_ || role_ != Role::Candidate || term != durable_.term || !granted) {
        return;
    }
    votes_ |= uint8_t(1u << sender);
    if (count_bits(votes_) >= majority()) {
        become_leader(now_ms);
    }
}

void RoundEngine::on_append(const uint8_t* p, size_t body, uint8_t sender, uint32_t now_ms) {
    uint8_t target = read_u8(p);
    uint32_t term = read_u32(p);
    uint32_t prev_index = read_u32(p);
    uint32_t prev_term = read_u32(p);
    uint32_t leader_commit = read_u32(p);
    uint8_t count = read_u8(p);
    if (target != device_ && target != TARGET_ALL) {
        return;
    }
    if (count > RAFT_ENTRIES_PER_PACKET || body != APPEND_HEADER_BYTES + size_t(count) * LOG_ENTRY_BYTES) {
        stats_.packets_rejected++;
        return;
    }
    if (term < durable_.term) {
        send_reply(sender, false, 0);  // a stale leader learns the newer term from this
        return;
    }
    become_follower(term, sender, now_ms);

    if (prev_index > last_index()) {
        send_reply(sender, false, last_index());  // hint: we only have this much
        return;
    }
    if (prev_index > durable_.snapshot_index && term_at(prev_index) != prev_term) {
        send_reply(sender, false, commit_index_);  // conflict: entries up to the commit surely match
        return;
    }
    bool changed = false;
    uint32_t index = prev_index;
    for (uint8_t i = 0; i < count; i++) {
        LogEntry entry = read_entry(p);
        uint32_t at = index + 1;
        if (at <= durable_.snapshot_index) {
            index = at;  // already in the snapshot (committed, so identical)
            continue;
        }
        if (at <= last_index()) {
            if (term_at(at) == entry.term) {
                index = at;
                continue;
            }
            if (at <= commit_index_) {
                break;  // never happens with a correct leader; refuse rather than drop a commit
            }
            durable_.log_count = int(at - durable_.snapshot_index - 1);  // conflict: drop it and all after
            changed = true;
        }
        if (durable_.log_count >= RAFT_MAX_LOG) {
            compact();
        }
        if (durable_.log_count >= RAFT_MAX_LOG) {
            break;  // full until we apply more; the leader will resend
        }
        durable_.log[durable_.log_count++] = entry;
        changed = true;
        index = at;
    }
    if (changed) {
        persist();
    }
    if (leader_commit > commit_index_) {
        commit_index_ = leader_commit < index ? leader_commit : index;
    }
    apply_committed(now_ms);
    send_reply(sender, true, index);
}

void RoundEngine::on_snapshot(const uint8_t* p, uint8_t sender, uint32_t now_ms) {
    uint8_t target = read_u8(p);
    uint32_t term = read_u32(p);
    uint32_t index = read_u32(p);
    uint32_t snapshot_term = read_u32(p);
    RoundState snapshot_state = read_state(p);
    if (target != device_) {
        return;
    }
    if (term < durable_.term) {
        send_reply(sender, false, 0);
        return;
    }
    become_follower(term, sender, now_ms);
    if (index <= commit_index_) {
        send_reply(sender, true, commit_index_);
        return;
    }
    // Keep entries after the snapshot if our log agrees at its index; otherwise start over.
    if (index <= last_index() && term_at(index) == snapshot_term) {
        uint32_t drop = index - durable_.snapshot_index;
        int remaining = durable_.log_count - int(drop);
        for (int i = 0; i < remaining; i++) {
            durable_.log[i] = durable_.log[i + int(drop)];
        }
        durable_.log_count = remaining;
    } else {
        durable_.log_count = 0;
    }
    durable_.snapshot_index = index;
    durable_.snapshot_term = snapshot_term;
    durable_.snapshot_state = snapshot_state;
    persist();
    state_ = snapshot_state;
    commit_index_ = index;
    applied_index_ = index;
    if (on_commit_ != nullptr) {
        LogEntry marker = {snapshot_term, uint8_t(LogKind::ModelCommit), snapshot_state.model_round, 0,
                           snapshot_state.model_crc, snapshot_state.model_samples, snapshot_state.epoch_sum};
        on_commit_(observer_context_, device_, 0, marker);  // index 0: "jumped to a snapshot"
    }
    send_reply(sender, true, index);
}

void RoundEngine::on_append_reply(const uint8_t* p, uint8_t sender, uint32_t now_ms) {
    uint8_t target = read_u8(p);
    uint32_t term = read_u32(p);
    bool success = read_u8(p) != 0;
    uint32_t match = read_u32(p);
    uint32_t need = read_u32(p);
    MemberReport report;
    report.round = read_u32(p);
    report.crc = read_u32(p);
    report.samples = read_u32(p);
    report.rmse = int16_t(read_u16(p));
    report.rmse_samples = read_u16(p);
    bool wants = read_u8(p) != 0;
    (void)need;  // the follower also asks for the model itself (BlobRequest)
    if (term > durable_.term) {
        become_follower(term, -1, now_ms);
        return;
    }
    if (target != device_ || role_ != Role::Leader || term != durable_.term) {
        return;
    }
    last_heard_ms_[sender] = now_ms;
    reports_[sender] = report;
    if (wants && rounds_wanted_ < ROUNDS_PER_CHANGE) {
        rounds_wanted_ = ROUNDS_PER_CHANGE;
    }
    if (success) {
        if (match > match_index_[sender]) {
            match_index_[sender] = match;
        }
        if (match + 1 > next_index_[sender]) {
            next_index_[sender] = match + 1;
        }
    } else {
        uint32_t next = match + 1;
        if (next < 1) {
            next = 1;
        }
        if (next < next_index_[sender]) {
            next_index_[sender] = next;
        }
        last_append_ms_ = now_ms - RAFT_HEARTBEAT_MS;  // resend soon
    }
}

// ======================================================================================
// Model transfers
// ======================================================================================

void RoundEngine::want_blob(uint32_t crc, uint8_t source, uint32_t now_ms) {
    if (crc == 0 || have_blob(crc) || (incoming_.active && incoming_.crc == crc)) {
        return;
    }
    if (incoming_.active) {
        return;  // one at a time; asked again later
    }
    incoming_.active = true;
    incoming_.crc = crc;
    incoming_.source = source == device_ ? TARGET_ALL : source;
    incoming_.received = 0;
    incoming_.last_progress_ms = now_ms - BLOB_RETRY_MS;  // ask on the next tick
    incoming_.retries = -1;
}

void RoundEngine::on_blob_request(const uint8_t* p, uint8_t sender) {
    (void)sender;
    uint8_t target = read_u8(p);
    uint32_t crc = read_u32(p);
    uint8_t mask = read_u8(p);
    if ((target != device_ && target != TARGET_ALL) || !have_blob(crc) || crc == 0) {
        return;
    }
    for (int i = 0; i < 2; i++) {
        if (outgoing_[i].mask != 0 && outgoing_[i].crc == crc) {
            outgoing_[i].mask |= mask;
            return;
        }
    }
    for (int i = 0; i < 2; i++) {
        if (outgoing_[i].mask == 0) {
            outgoing_[i] = {crc, mask};
            return;
        }
    }
}

void RoundEngine::on_blob_chunk(const uint8_t* p, size_t body, uint32_t now_ms) {
    uint32_t crc = read_u32(p);
    uint8_t index = read_u8(p);
    uint8_t total = read_u8(p);
    uint8_t length = read_u8(p);
    if (!incoming_.active || incoming_.crc != crc) {
        return;  // not something we're collecting
    }
    size_t expected = index + 1 < BLOB_CHUNKS ? BLOB_CHUNK_DATA : MODEL_BLOB_BYTES - BLOB_CHUNK_DATA * (BLOB_CHUNKS - 1);
    if (total != BLOB_CHUNKS || index >= BLOB_CHUNKS || length != expected ||
        body != BLOB_CHUNK_HEADER_BYTES + length) {
        stats_.packets_rejected++;
        return;
    }
    std::memcpy(incoming_.bytes + size_t(index) * BLOB_CHUNK_DATA, p, length);
    incoming_.received |= uint8_t(1u << index);
    incoming_.last_progress_ms = now_ms;
    incoming_.retries = 0;
    if (incoming_.received != uint8_t((1u << BLOB_CHUNKS) - 1)) {
        return;
    }
    incoming_.active = false;
    uint32_t actual = crc32(incoming_.bytes, MODEL_BLOB_BYTES);
    if (actual == 0) {
        actual = 1;
    }
    ModelBlob blob;
    if (actual != crc || !decode_model(incoming_.bytes, MODEL_BLOB_BYTES, blob)) {
        return;  // damaged: it will be asked for again
    }
    blob_arrived(blob, crc, now_ms);
}

void RoundEngine::blob_arrived(const ModelBlob& blob, uint32_t crc, uint32_t now_ms) {
    (void)now_ms;
    if (role_ == Role::Leader && state_.open && collect_round_ == state_.round) {
        for (int m = 0; m < MAX_DEVICES; m++) {
            const MemberReport& report = reports_[m];
            if (((members_ >> m) & 1u) && !((collected_ >> m) & 1u) && report.round == collect_round_ &&
                report.crc == crc && report.samples > 0) {
                for (int k = 0; k < MLP_PARAMS; k++) {
                    sum_[k] += double(blob.mlp.w[k]) * double(report.samples);
                }
                sum_samples_ += report.samples;
                collected_ |= uint8_t(1u << m);
                return;
            }
        }
    }
    if (blob_needed(crc)) {
        keep_pending(blob, crc);  // never overwrite pending_ with something nobody asked for
    }
}

// Raft's rule: vouch only for what is on stable storage. A hub that vouched for a model and then
// lost power must still have it, or a committed entry could point at a model nobody holds.
void RoundEngine::keep_pending(const ModelBlob& blob, uint32_t crc) {
    pending_ = blob;
    pending_crc_ = crc;
    if (store_ != nullptr) {
        encode_model(pending_, blob_buffer_, sizeof(blob_buffer_));
        store_->save(RoundStore::PENDING, blob_buffer_, MODEL_BLOB_BYTES);
    }
}

// A model the log or the state refers to, that we don't hold yet.
bool RoundEngine::blob_needed(uint32_t crc) const {
    if (crc == 0 || crc == model_held_crc_) {
        return false;
    }
    if (crc == state_.model_crc || crc == state_.base_crc) {
        return true;
    }
    for (uint32_t index = applied_index_ + 1; index <= last_index(); index++) {
        const LogEntry* entry = entry_at(index);
        if (entry != nullptr && (entry->model_crc == crc || entry->base_crc == crc)) {
            return true;
        }
    }
    return false;
}

void RoundEngine::blob_transfers(uint32_t now_ms) {
    if (incoming_.active && now_ms - incoming_.last_progress_ms >= BLOB_RETRY_MS) {
        incoming_.retries++;
        if (incoming_.retries > BLOB_MAX_RETRIES) {
            incoming_.active = false;  // asked for again when still needed
        } else {
            uint8_t* p = buffer_;
            write_u8(p, PACKET_MAGIC);
            write_u8(p, uint8_t(RoundPacket::BlobRequest));
            write_u8(p, device_);
            write_u8(p, incoming_.retries >= 3 ? TARGET_ALL : incoming_.source);  // anyone who has it
            write_u32(p, incoming_.crc);
            write_u8(p, uint8_t(~incoming_.received & ((1u << BLOB_CHUNKS) - 1)));
            send_packet(buffer_, BLOB_REQUEST_BYTES);
            incoming_.last_progress_ms = now_ms;
        }
    }
    int sent = 0;
    for (int i = 0; i < 2 && sent < 4; i++) {
        OutgoingBlob& out = outgoing_[i];
        if (out.mask == 0) {
            continue;
        }
        ModelBlob blob;
        if (!find_blob(out.crc, blob)) {
            out.mask = 0;
            continue;
        }
        encode_model(blob, blob_buffer_, sizeof(blob_buffer_));
        for (int c = 0; c < BLOB_CHUNKS && sent < 4; c++) {  // paced: at most 4 chunks per tick
            if (!((out.mask >> c) & 1u)) {
                continue;
            }
            size_t length = c + 1 < BLOB_CHUNKS ? BLOB_CHUNK_DATA : MODEL_BLOB_BYTES - BLOB_CHUNK_DATA * (BLOB_CHUNKS - 1);
            uint8_t* p = buffer_;
            write_u8(p, PACKET_MAGIC);
            write_u8(p, uint8_t(RoundPacket::BlobChunk));
            write_u8(p, device_);
            write_u32(p, out.crc);
            write_u8(p, uint8_t(c));
            write_u8(p, uint8_t(BLOB_CHUNKS));
            write_u8(p, uint8_t(length));
            std::memcpy(p, blob_buffer_ + size_t(c) * BLOB_CHUNK_DATA, length);
            send_packet(buffer_, BLOB_CHUNK_HEADER_BYTES + length);
            stats_.blob_bytes_sent += uint32_t(length);
            out.mask &= uint8_t(~(1u << c));
            sent++;
        }
    }
}

// ======================================================================================
// Rounds
// ======================================================================================

bool RoundEngine::log_round_open(uint32_t& round) const {
    for (uint32_t index = last_index(); index > durable_.snapshot_index; index--) {
        const LogEntry* entry = entry_at(index);
        if (entry->kind == uint8_t(LogKind::RoundStart)) {
            round = entry->round;
            return true;
        }
        if (entry->kind == uint8_t(LogKind::ModelCommit)) {
            round = entry->round;
            return false;
        }
    }
    round = durable_.snapshot_state.round;
    return durable_.snapshot_state.open != 0;
}

void RoundEngine::leader_rounds(uint32_t now_ms) {
    uint32_t epochs = replica_ != nullptr ? replica_->epoch_sum() : 0;
    if (epochs > state_.epoch_sum && rounds_wanted_ < ROUNDS_PER_CHANGE && !state_.open) {
        rounds_wanted_ = ROUNDS_PER_CHANGE;  // a deletion: retrain from fresh weights
    }
    if (wants_rounds_ && rounds_wanted_ < ROUNDS_PER_CHANGE) {
        rounds_wanted_ = ROUNDS_PER_CHANGE;  // our own new samples (recorded while we were a follower)
    }
    // An entry from an older term names a model nobody here holds (it left with the old leader).
    // After a few seconds of asking, close that round again with the model we have instead.
    uint32_t vouched = durable_match();
    if (vouched < last_index() && now_ms - became_leader_ms_ > SUPERSEDE_AFTER_MS) {
        const LogEntry* lost = entry_at(vouched + 1);
        if (lost != nullptr && lost->term < durable_.term && lost->kind == uint8_t(LogKind::ModelCommit) &&
            (state_.model_crc == 0 || model_held_crc_ == state_.model_crc)) {
            LogEntry again = {durable_.term, uint8_t(LogKind::ModelCommit), lost->round, lost->base_crc,
                              state_.model_crc, state_.model_samples, lost->epoch_sum};
            if (append_local(again)) {
                became_leader_ms_ = now_ms;  // don't stack these up
                last_append_ms_ = now_ms - RAFT_HEARTBEAT_MS;
            }
            return;
        }
    }
    uint32_t round = 0;
    if (!log_round_open(round)) {
        bool settled = applied_index_ == last_index() &&
                       (state_.model_crc == 0 || model_held_crc_ == state_.model_crc);
        if (rounds_wanted_ > 0 && settled && now_ms - round_end_ms_ >= ROUND_GAP_MS) {
            bool reset = epochs > state_.epoch_sum || state_.model_crc == 0;
            LogEntry start = {durable_.term, uint8_t(LogKind::RoundStart), state_.round + 1,
                              reset ? 0u : state_.model_crc, 0, 0, epochs};
            if (append_local(start)) {
                rounds_wanted_--;
                last_append_ms_ = now_ms - RAFT_HEARTBEAT_MS;
            }
        }
        return;
    }
    if (state_.open && state_.round == round && applied_index_ == last_index()) {
        collect_updates(now_ms);
    }
}

void RoundEngine::collect_updates(uint32_t now_ms) {
    if (collect_round_ != state_.round) {
        collect_round_ = state_.round;
        collect_start_ms_ = now_ms;
        collected_ = 0;
        for (int k = 0; k < MLP_PARAMS; k++) {
            sum_[k] = 0;
        }
        sum_samples_ = 0;
    }
    reports_[device_] = {update_ready_ ? update_round_ : 0, update_crc_, update_samples_, own_rmse_,
                         own_rmse_samples_};
    bool everyone = true;
    for (int m = 0; m < MAX_DEVICES; m++) {
        if (!((members_ >> m) & 1u) || ((collected_ >> m) & 1u)) {
            continue;
        }
        const MemberReport& report = reports_[m];
        bool online = m == device_ || now_ms - last_heard_ms_[m] < MEMBER_ONLINE_MS;
        if (report.round != collect_round_) {
            if (online) {
                everyone = false;  // still training (or hasn't heard the round yet)
            }
            continue;
        }
        if (report.samples == 0 || report.crc == 0) {
            collected_ |= uint8_t(1u << m);  // nothing to add
            continue;
        }
        ModelBlob blob;
        if (m == device_ ? find_blob(report.crc, blob) : false) {
            for (int k = 0; k < MLP_PARAMS; k++) {
                sum_[k] += double(blob.mlp.w[k]) * double(report.samples);
            }
            sum_samples_ += report.samples;
            collected_ |= uint8_t(1u << m);
            continue;
        }
        if (online) {
            everyone = false;
        }
        want_blob(report.crc, uint8_t(m), now_ms);
    }
    if (everyone || now_ms - collect_start_ms_ >= ROUND_COLLECT_MS) {
        finish_round(now_ms);
    }
}

void RoundEngine::finish_round(uint32_t now_ms) {
    (void)now_ms;
    LogEntry commit = {durable_.term, uint8_t(LogKind::ModelCommit), collect_round_, state_.base_crc, 0, 0,
                       state_.epoch_sum};
    if (sum_samples_ > 0) {
        ModelBlob average;
        average.round = collect_round_;
        average.samples = sum_samples_;
        average.epoch_sum = state_.epoch_sum;
        for (int k = 0; k < MLP_PARAMS; k++) {
            average.mlp.w[k] = float(sum_[k] / double(sum_samples_));  // FedAvg: weighted mean
        }
        keep_pending(average, model_crc(average));  // on flash before the entry exists
        commit.model_crc = pending_crc_;
        commit.samples = sum_samples_;
    } else {
        // Nobody had data this round: keep the starting model (none, after a reset).
        commit.model_crc = state_.base_crc;
        commit.samples = state_.base_crc != 0 && state_.base_crc == state_.model_crc ? state_.model_samples : 0;
    }
    if (incoming_.active && incoming_.crc != commit.model_crc) {
        incoming_.active = false;  // a late update: the round is closed without it
    }
    if (append_local(commit)) {
        collect_round_ = 0;
        last_append_ms_ = now_ms - RAFT_HEARTBEAT_MS;
    }
}

bool RoundEngine::sample_dead(const PointerSample& sample) const {
    return replica_ != nullptr && sample.user_epoch != uint16_t(replica_->user_epoch(sample.user) & 0xFFFFu);
}

bool RoundEngine::sample_dead_thunk(void* context, const PointerSample& sample) {
    return static_cast<RoundEngine*>(context)->sample_dead(sample);
}

int RoundEngine::purge_dead_samples() {
    return samples_ != nullptr ? samples_->remove_if(&RoundEngine::sample_dead_thunk, this) : 0;
}

void RoundEngine::train_step(uint32_t now_ms) {
    if (!state_.open) {
        training_ = false;
        return;
    }
    if (applied_index_ < commit_index_) {
        return;  // still catching up: this round may be long over
    }
    uint32_t round = state_.round;
    if (update_ready_ && update_round_ == round) {
        return;
    }
    if (!training_ || training_round_ != round) {
        training_ = false;
        uint32_t epochs = replica_ != nullptr ? replica_->epoch_sum() : 0;
        purge_dead_samples();
        int count = samples_ != nullptr ? samples_->count() : 0;
        if (epochs < state_.epoch_sum || count < MIN_TRAIN_SAMPLES) {
            // Too little data, or a deletion we haven't heard of yet: offer nothing this round.
            update_ready_ = true;
            update_round_ = round;
            update_crc_ = 0;
            update_samples_ = 0;
            return;
        }
        if (state_.base_crc == 0) {
            training_mlp_.init(MLP_INIT_SEED);
        } else {
            ModelBlob base;
            if (!find_blob(state_.base_crc, base)) {
                want_blob(state_.base_crc, uint8_t(leader_ >= 0 ? leader_ : TARGET_ALL), now_ms);
                return;
            }
            training_mlp_ = base.mlp;
        }
        training_ = true;
        training_round_ = round;
        train_count_ = count;
        train_step_ = 0;
        train_total_ = count * LOCAL_EPOCHS;
        // Visit samples in a scrambled order without storing a permutation: a step coprime with n.
        train_stride_ = 1;
        for (int candidate = count / 2 + 1; candidate < count + 64; candidate++) {
            int a = candidate, b = count;
            while (b != 0) {
                int t = a % b;
                a = b;
                b = t;
            }
            if (a == 1) {
                train_stride_ = candidate % count == 0 ? 1 : candidate;
                break;
            }
        }
        train_offset_ = int(random_below(uint32_t(count)));
    }
    PointerSample sample;
    int32_t features[FACE_FEATURES];
    for (int k = 0; k < TRAIN_STEPS_PER_TICK && train_step_ < train_total_; k++, train_step_++) {
        int epoch = train_step_ / train_count_;
        int i = train_step_ % train_count_;
        int index = int((int64_t(train_offset_) + int64_t(i) * train_stride_ + int64_t(epoch) * 7) % train_count_);
        if (!samples_->read(index, sample) || sample_dead(sample)) {
            continue;
        }
        for (int f = 0; f < FACE_FEATURES; f++) {
            features[f] = sample.features[f];
        }
        training_mlp_.train(features, sample.target_x, sample.target_y, MLP_LEARNING_RATE);
    }
    if (train_step_ < train_total_) {
        return;
    }
    training_ = false;
    update_.round = round;
    update_.samples = uint32_t(train_count_);
    update_.epoch_sum = state_.epoch_sum;
    update_.mlp = training_mlp_;
    update_crc_ = model_crc(update_);
    update_round_ = round;
    update_samples_ = uint32_t(train_count_);
    update_ready_ = true;
    wants_rounds_ = false;
    stats_.updates_trained++;
}

void RoundEngine::evaluate_step() {
    if (!evaluating_) {
        return;
    }
    if (model_held_crc_ == 0 || samples_ == nullptr) {
        evaluating_ = false;
        own_rmse_ = -1;
        return;
    }
    PointerSample sample;
    int32_t features[FACE_FEATURES];
    int count = samples_->count();
    for (int k = 0; k < TRAIN_STEPS_PER_TICK && eval_next_ < count; k++, eval_next_++) {
        if (!samples_->read(eval_next_, sample) || sample_dead(sample)) {
            continue;
        }
        for (int f = 0; f < FACE_FEATURES; f++) {
            features[f] = sample.features[f];
        }
        float x = 0, y = 0;
        model_.mlp.predict(features, x, y);
        double dx = double(x) - sample.target_x * 0.001;
        double dy = double(y) - sample.target_y * 0.001;
        eval_sum_ += dx * dx + dy * dy;
        eval_count_++;
    }
    if (eval_next_ < count) {
        return;
    }
    evaluating_ = false;
    own_rmse_samples_ = eval_count_;
    own_rmse_ = eval_count_ > 0 ? int(std::lround(std::sqrt(eval_sum_ / (2.0 * eval_count_)) * 1000.0)) : -1;
}

// ======================================================================================
// Hub side and the main loop
// ======================================================================================

Result RoundEngine::add_sample(uint16_t user, const int32_t features[FACE_FEATURES], int32_t target_x,
                               int32_t target_y) {
    if (samples_ == nullptr || !is_member()) {
        return Result::Ok;  // not taking part: the ridge model still learns from the sample
    }
    PointerSample sample;
    sample.user = user;
    sample.user_epoch = uint16_t((replica_ != nullptr ? replica_->user_epoch(user) : 0) & 0xFFFFu);
    for (int f = 0; f < FACE_FEATURES; f++) {
        sample.features[f] = int16_t(features[f]);  // |feature| <= 2000 fits
    }
    sample.target_x = int16_t(target_x);
    sample.target_y = int16_t(target_y);
    if (!samples_->append(sample)) {
        purge_dead_samples();
        if (!samples_->append(sample)) {
            return Result::StoreFull;
        }
    }
    request_rounds();
    return Result::Ok;
}

void RoundEngine::request_rounds() {
    wants_rounds_ = true;
    if (role_ == Role::Leader) {
        rounds_wanted_ = ROUNDS_PER_CHANGE;
    }
}

bool RoundEngine::model_ready() const {
    if (model_held_crc_ == 0 || model_held_crc_ != state_.model_crc) {
        return false;
    }
    uint32_t epochs = replica_ != nullptr ? replica_->epoch_sum() : 0;
    return model_.epoch_sum >= epochs;  // trained after every deletion we know about
}

RoundStatus RoundEngine::status(uint32_t now_ms) const {
    RoundStatus s = {};
    s.role = role_;
    s.term = durable_.term;
    s.leader = leader_;
    s.commit_index = commit_index_;
    s.last_index = last_index();
    s.state = state_;
    s.training = training_;
    s.model_ready = model_ready();
    s.own_samples = samples_ != nullptr ? samples_->count() : 0;
    s.own_rmse = own_rmse_;
    s.mesh_rmse = -1;
    s.members = members_;
    s.online = uint8_t(1u << device_);
    if (role_ == Role::Leader) {
        double weighted = 0;
        double total = 0;
        for (int m = 0; m < MAX_DEVICES; m++) {
            if (!((members_ >> m) & 1u)) {
                continue;
            }
            bool online = m == device_ || now_ms - last_heard_ms_[m] < MEMBER_ONLINE_MS;
            if (m != device_ && online) {
                s.online |= uint8_t(1u << m);
            }
            int rmse = m == device_ ? own_rmse_ : reports_[m].rmse;
            int count = m == device_ ? own_rmse_samples_ : reports_[m].rmse_samples;
            if (online && rmse >= 0 && count > 0) {
                weighted += double(rmse) * double(rmse) * count;
                total += count;
            }
        }
        s.mesh_rmse = total > 0 ? int(std::lround(std::sqrt(weighted / total))) : -1;
    } else if (leader_ >= 0 && now_ms - last_leader_contact_ms_ < MEMBER_ONLINE_MS) {
        s.online |= uint8_t(1u << leader_);
    }
    s.elections = stats_.elections;
    s.rounds_committed = stats_.rounds_committed;
    s.blob_bytes_sent = stats_.blob_bytes_sent;
    return s;
}

void RoundEngine::tick(uint32_t now_ms) {
    if (!is_member()) {
        return;
    }
    // A deletion arrived through the CRDT: drop that person's raw samples right away.
    uint32_t epochs = replica_ != nullptr ? replica_->epoch_sum() : 0;
    if (epochs != seen_epoch_sum_) {
        purge_dead_samples();
        seen_epoch_sum_ = epochs;
    }
    if (role_ != Role::Leader && int32_t(now_ms - election_deadline_ms_) >= 0) {
        if (role_ == Role::Candidate) {
            start_election(now_ms);  // split vote: try again with a new term
        } else {
            start_pre_vote(now_ms);  // no leader heard for a while: could we win?
        }
    }
    if ((role_ == Role::Candidate || pre_voting_) && now_ms - last_vote_request_ms_ >= RAFT_VOTE_RETRY_MS) {
        send_vote_request(role_ != Role::Candidate);  // the radio loses packets: ask again
        last_vote_request_ms_ = now_ms;
    }
    if (role_ == Role::Leader && now_ms - became_leader_ms_ > RAFT_ELECTION_MAX_MS) {
        // CheckQuorum: a leader that hears no majority steps down (it could commit nothing anyway).
        int heard = 1;
        for (int m = 0; m < MAX_DEVICES; m++) {
            if (m != device_ && ((members_ >> m) & 1u) && now_ms - last_heard_ms_[m] < RAFT_ELECTION_MAX_MS) {
                heard++;
            }
        }
        if (heard < majority()) {
            role_ = Role::Follower;
            leader_ = -1;
            reset_election_timer(now_ms);
        }
    }
    if (role_ == Role::Leader) {
        advance_commit();
        if (now_ms - last_append_ms_ >= RAFT_HEARTBEAT_MS) {
            last_append_ms_ = now_ms;
            for (int m = 0; m < MAX_DEVICES; m++) {
                if (m != device_ && ((members_ >> m) & 1u) && next_index_[m] <= last_index()) {
                    send_append(uint8_t(m), now_ms);  // behind: send what it's missing
                }
            }
            send_append(TARGET_ALL, now_ms);  // heartbeat for everyone (and the commit index)
        }
    }
    apply_committed(now_ms);
    if (durable_.log_count > RAFT_MAX_LOG / 2) {
        compact();
    }
    // An entry we hold but can't vouch for yet: fetch its model (from the leader, else anyone).
    uint32_t vouched = durable_match();
    if (vouched < last_index()) {
        const LogEntry* entry = entry_at(vouched + 1);
        if (entry != nullptr) {
            want_blob(entry->model_crc, uint8_t(leader_ >= 0 && leader_ != device_ ? leader_ : TARGET_ALL), now_ms);
        }
    }
    // The current model may be missing after a reboot or a snapshot: fetch it.
    if (state_.model_crc != 0 && model_held_crc_ != state_.model_crc && applied_index_ == commit_index_) {
        ModelBlob blob;
        if (find_blob(state_.model_crc, blob)) {
            model_ = blob;
            model_held_crc_ = state_.model_crc;
            model_version_++;
            evaluating_ = true;
            eval_next_ = 0;
            eval_sum_ = 0;
            eval_count_ = 0;
            if (store_ != nullptr) {
                encode_model(model_, blob_buffer_, sizeof(blob_buffer_));
                store_->save(RoundStore::MODEL, blob_buffer_, MODEL_BLOB_BYTES);
            }
        } else {
            want_blob(state_.model_crc, uint8_t(leader_ >= 0 && leader_ != device_ ? leader_ : TARGET_ALL), now_ms);
        }
    }
    if (role_ == Role::Leader) {
        leader_rounds(now_ms);
    }
    train_step(now_ms);
    evaluate_step();
    blob_transfers(now_ms);
}

}  // namespace meshstate
