// Unit tests for the pointer model's Raft + FedAvg rounds (rounds.h). Run: pio test -e native
// Partitions, reboots and a lossy radio over many seeds: .pio/build/native/program --raft 50

#include <unity.h>

#include <cmath>
#include <cstring>

#include "replica.h"
#include "rounds.h"

using namespace meshstate;

constexpr int HUBS = 3;
static MemoryStore<MAX_SLOTS> slot_stores[HUBS];
static Replica replicas[HUBS];
static MemorySampleStore<MAX_POINTER_SAMPLES> sample_stores[HUBS];
static MemoryRoundStore<ROUND_STORE_BYTES> round_stores[HUBS];
static RoundEngine engines[HUBS];

// A perfect radio: every packet reaches every other hub, in order, unless a test cuts a hub off
// or asks to damage the next packet.
struct Packet {
    int from;
    uint8_t length;
    uint8_t data[256];
};
static Packet queue[4096];
static int queued = 0;
static bool cut_off[HUBS] = {};
static bool damage_next = false;
static int contexts[HUBS] = {0, 1, 2};
static uint32_t now_ms = 0;

static void radio_send(void* context, const uint8_t* data, size_t length) {
    int from = *static_cast<int*>(context);
    if (queued < 4096) {
        Packet& p = queue[queued++];
        p.from = from;
        p.length = uint8_t(length);
        std::memcpy(p.data, data, length);
        if (damage_next) {
            p.data[5] ^= 0x40;
            damage_next = false;
        }
    }
}

static void run(uint32_t duration_ms, int hubs = HUBS) {
    for (uint32_t end = now_ms + duration_ms; now_ms < end; now_ms += 5) {
        int count = queued;
        static Packet in_flight[4096];
        std::memcpy(in_flight, queue, sizeof(Packet) * size_t(count));
        queued = 0;
        for (int i = 0; i < count; i++) {
            for (int to = 0; to < hubs; to++) {
                if (to != in_flight[i].from && !cut_off[to] && !cut_off[in_flight[i].from]) {
                    engines[to].on_packet(in_flight[i].data, in_flight[i].length, now_ms);
                }
            }
        }
        for (int hub = 0; hub < hubs; hub++) {
            engines[hub].tick(now_ms);
        }
    }
}

static void start(int hubs) {
    now_ms = 1000;
    queued = 0;
    damage_next = false;
    for (int hub = 0; hub < HUBS; hub++) {
        cut_off[hub] = false;
        slot_stores[hub].wipe();
        replicas[hub].begin(uint8_t(hub), &slot_stores[hub]);
        sample_stores[hub].wipe();
        round_stores[hub].wipe();
    }
    uint8_t members = uint8_t((1u << hubs) - 1u);
    for (int hub = 0; hub < hubs; hub++) {
        engines[hub].begin(uint8_t(hub), members, &replicas[hub], &sample_stores[hub], &round_stores[hub], radio_send,
                           &contexts[hub], now_ms);
    }
}

// A person whose head turns with the target: x ~ feature 0, y ~ feature 1 (plus a curve).
static uint32_t rng = 7;
static int32_t noise(int32_t amplitude) {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return int32_t(rng % uint32_t(2 * amplitude + 1)) - amplitude;
}
static void features_for(int32_t tx, int32_t ty, int32_t features[FACE_FEATURES]) {
    for (int f = 0; f < FACE_FEATURES; f++) {
        features[f] = noise(20);
    }
    features[0] = int32_t(700 * std::tanh((tx - 500) / 400.0)) + noise(10);
    features[1] = int32_t(600 * std::tanh((ty - 500) / 400.0)) + noise(10);
}
static void add_samples(int hub, uint16_t user, int count) {
    int32_t features[FACE_FEATURES];
    for (int i = 0; i < count; i++) {
        int32_t tx = int32_t((i * 389) % 1001);
        int32_t ty = int32_t((i * 613) % 1001);
        features_for(tx, ty, features);
        TEST_ASSERT_EQUAL(int(Result::Ok), int(engines[hub].add_sample(user, features, tx, ty)));
    }
}
static int leaders(int hubs) {
    int count = 0;
    for (int hub = 0; hub < hubs; hub++) {
        count += engines[hub].status(now_ms).role == Role::Leader ? 1 : 0;
    }
    return count;
}

void setUp() {}
void tearDown() {}

void test_mlp_learns_and_round_trips() {
    Mlp mlp;
    mlp.init(MLP_INIT_SEED);
    int32_t features[FACE_FEATURES];
    double before = 0, after = 0;
    for (int pass = 0; pass < 200; pass++) {
        double total = 0;
        for (int i = 0; i < 100; i++) {
            int32_t tx = int32_t((i * 389) % 1001);
            int32_t ty = int32_t((i * 613) % 1001);
            features_for(tx, ty, features);
            total += mlp.train(features, tx, ty, MLP_LEARNING_RATE);
        }
        if (pass == 0) {
            before = total;
        }
        after = total;
    }
    TEST_ASSERT_TRUE(after < before * 0.1);  // squared error falls by 10x or more

    ModelBlob blob = {3, 100, 0, mlp};
    uint8_t bytes[MODEL_BLOB_BYTES];
    TEST_ASSERT_EQUAL(MODEL_BLOB_BYTES, encode_model(blob, bytes, sizeof(bytes)));
    ModelBlob back;
    TEST_ASSERT_TRUE(decode_model(bytes, sizeof(bytes), back));
    TEST_ASSERT_EQUAL(0, std::memcmp(blob.mlp.w, back.mlp.w, sizeof(blob.mlp.w)));
    TEST_ASSERT_EQUAL_UINT32(model_crc(blob), model_crc(back));
    float nan = std::nanf("");
    std::memcpy(bytes + 12, &nan, 4);  // a broken network is never installed
    TEST_ASSERT_FALSE(decode_model(bytes, sizeof(bytes), back));
}

void test_single_hub_trains_alone() {
    start(1);
    add_samples(0, 1, 120);
    run(15000, 1);
    RoundStatus s = engines[0].status(now_ms);
    TEST_ASSERT_EQUAL(int(Role::Leader), int(s.role));
    TEST_ASSERT_TRUE(s.model_ready);
    TEST_ASSERT_TRUE(s.own_rmse >= 0 && s.own_rmse < 80);  // error on its samples, x1000 of the screen
    run(10000, 1);
    TEST_ASSERT_EQUAL_UINT32(s.state.model_round, engines[0].status(now_ms).state.model_round);  // rounds stopped
    TEST_ASSERT_TRUE(s.state.model_round <= uint32_t(ROUNDS_PER_CHANGE) + 1);
}

void test_three_hubs_agree_on_one_model() {
    start(3);
    run(4000);
    TEST_ASSERT_EQUAL(1, leaders(3));
    add_samples(0, 1, 80);
    add_samples(1, 2, 80);
    add_samples(2, 3, 80);
    run(30000);
    uint32_t crc = engines[0].status(now_ms).state.model_crc;
    TEST_ASSERT_NOT_EQUAL(0u, crc);
    for (int hub = 0; hub < 3; hub++) {
        RoundStatus s = engines[hub].status(now_ms);
        TEST_ASSERT_TRUE(s.model_ready);
        TEST_ASSERT_EQUAL_HEX32(crc, s.state.model_crc);
        TEST_ASSERT_EQUAL_UINT32(240u, s.state.model_samples);  // FedAvg used all three hubs' samples
        TEST_ASSERT_EQUAL(0, std::memcmp(engines[0].model().mlp.w, engines[hub].model().mlp.w, sizeof(Mlp)));
    }
}

void test_minority_cannot_commit_but_majority_can() {
    start(3);
    run(4000);
    add_samples(0, 1, 60);
    run(15000);
    uint32_t round_before = engines[0].status(now_ms).state.model_round;
    int leader = engines[0].status(now_ms).leader;
    TEST_ASSERT_TRUE(leader >= 0);
    cut_off[leader] = true;  // the leader alone (a minority of 1) vs the other two
    add_samples(leader, 1, 30);
    for (int hub = 0; hub < 3; hub++) {
        if (hub != leader) {
            add_samples(hub, uint16_t(hub + 2), 30);
        }
    }
    run(20000);
    TEST_ASSERT_TRUE(engines[leader].status(now_ms).state.model_round <= round_before + 1);
    int other = leader == 0 ? 1 : 0;
    RoundStatus s = engines[other].status(now_ms);
    TEST_ASSERT_EQUAL(int(Role::Leader), int(engines[s.leader].status(now_ms).role));
    TEST_ASSERT_NOT_EQUAL(leader, s.leader);
    TEST_ASSERT_TRUE(s.state.model_round > round_before + 1);
    cut_off[leader] = false;
    run(15000);
    TEST_ASSERT_EQUAL(1, leaders(3));
    TEST_ASSERT_EQUAL_HEX32(engines[other].status(now_ms).state.model_crc, engines[leader].status(now_ms).state.model_crc);
}

void test_deletion_retrains_without_the_person() {
    start(3);
    run(4000);
    add_samples(0, 1, 60);
    add_samples(1, 2, 60);
    run(25000);
    TEST_ASSERT_EQUAL_UINT32(120u, engines[2].status(now_ms).state.model_samples);
    // Person 2 deletes their data at hub 2 (they recorded at hub 1). In the real system the
    // CRDT carries the deletion counter; here we hand it to every replica directly.
    int removed = 0;
    TEST_ASSERT_EQUAL(int(Result::Ok), int(replicas[2].delete_user(2, removed)));
    TEST_ASSERT_FALSE(engines[2].model_ready());  // stops using a model trained with their data
    replicas[0].merge_user_epoch(2, replicas[2].user_epoch(2));
    replicas[1].merge_user_epoch(2, replicas[2].user_epoch(2));
    run(25000);
    TEST_ASSERT_EQUAL(0, sample_stores[1].count());  // hub 1 dropped person 2's raw samples
    for (int hub = 0; hub < 3; hub++) {
        RoundStatus s = engines[hub].status(now_ms);
        TEST_ASSERT_TRUE(s.model_ready);
        TEST_ASSERT_EQUAL_UINT32(60u, s.state.model_samples);  // only person 1 left
        TEST_ASSERT_EQUAL_UINT32(replicas[hub].epoch_sum(), engines[hub].model().epoch_sum);
    }
}

void test_damaged_packets_are_ignored() {
    start(3);
    run(4000);
    uint32_t rejected = 0;
    for (int i = 0; i < 20; i++) {
        damage_next = true;
        run(300);
    }
    for (int hub = 0; hub < 3; hub++) {
        rejected += engines[hub].stats().packets_rejected;
    }
    TEST_ASSERT_TRUE(rejected >= 20);  // each damaged packet reached two hubs, both refused it
    TEST_ASSERT_EQUAL(1, leaders(3));
}

void test_restart_keeps_term_log_and_model() {
    start(3);
    run(4000);
    add_samples(0, 1, 60);
    run(20000);
    RoundStatus before = engines[1].status(now_ms);
    engines[1].begin(1, 0x07, &replicas[1], &sample_stores[1], &round_stores[1], radio_send, &contexts[1], now_ms);
    RoundStatus after = engines[1].status(now_ms);
    TEST_ASSERT_EQUAL_UINT32(before.term, after.term);
    TEST_ASSERT_EQUAL_UINT32(before.last_index, after.last_index);
    TEST_ASSERT_TRUE(engines[1].model_ready() || after.state.model_round < before.state.model_round);
    run(5000);
    TEST_ASSERT_TRUE(engines[1].model_ready());
    TEST_ASSERT_EQUAL_HEX32(engines[0].status(now_ms).state.model_crc, engines[1].status(now_ms).state.model_crc);
}

int main() {
    UNITY_BEGIN();
    RUN_TEST(test_mlp_learns_and_round_trips);
    RUN_TEST(test_single_hub_trains_alone);
    RUN_TEST(test_three_hubs_agree_on_one_model);
    RUN_TEST(test_minority_cannot_commit_but_majority_can);
    RUN_TEST(test_deletion_retrains_without_the_person);
    RUN_TEST(test_damaged_packets_are_ignored);
    RUN_TEST(test_restart_keeps_term_log_and_model);
    return UNITY_END();
}
