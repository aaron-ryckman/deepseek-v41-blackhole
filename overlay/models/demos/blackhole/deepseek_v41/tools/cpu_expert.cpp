// SPDX-License-Identifier: Apache-2.0
// One expert on one row, on the host, from the retained BFP4 pages.
//
// A BFP4 tile holds 64 exponent bytes, one for each 16-value face row, then 512 bytes of
// nibbles, low nibble first: sign in bit 3, magnitude q in 0..7, value q * 2^(E - 129).
//
// Tasks walk the pages in memory order, so the hardware prefetcher can stream them. Each bank
// owns its own output columns, so a task's outputs are its alone and no reduction is needed.
// Gate and up sit side by side in the pages and are read in one pass.
//
// Workers are pinned, one to a core. After a job they spin briefly, so the three jobs of one expert and
// the next expert of the same layer find them hot, then sleep until woken. An idle server burns no cores.

#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>

#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace {

constexpr int kTileBytes = 576;
// How long a worker spins after its last job before it sleeps. DS41_CPU_EXPERT_SPIN_US overrides it.
int64_t spin_ns = 150'000;

struct Pow2 {
    float value[256];
    Pow2() {
        for (int e = 0; e < 256; ++e) {
            value[e] = e == 0 ? 0.0f : std::ldexp(1.0f, e - 129);
        }
    }
};
const Pow2 kPow2;

inline void row16(const __m128i signed_table, const uint8_t* nibbles, const __m256 factor, float* out) {
    const __m128i packed = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(nibbles));
    const __m128i mask = _mm_set1_epi8(0x0f);
    const __m128i low = _mm_and_si128(packed, mask);
    const __m128i high = _mm_and_si128(_mm_srli_epi16(packed, 4), mask);
    const __m128i values = _mm_shuffle_epi8(signed_table, _mm_unpacklo_epi8(low, high));
    const __m256 first = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(values));
    const __m256 second = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(values, 8)));
    _mm256_storeu_ps(out, _mm256_fmadd_ps(first, factor, _mm256_loadu_ps(out)));
    _mm256_storeu_ps(out + 8, _mm256_fmadd_ps(second, factor, _mm256_loadu_ps(out + 8)));
}

inline void tile_multiply(const uint8_t* tile, const float* in, float* out) {
    const __m128i table = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 0, -1, -2, -3, -4, -5, -6, -7);
    const uint8_t* exponent = tile;
    const uint8_t* nibbles = tile + 64;
    for (int face_row = 0; face_row < 2; ++face_row) {
        for (int row = 0; row < 16; ++row) {
            const float input = in[face_row * 16 + row];
            const __m256 left = _mm256_set1_ps(input * kPow2.value[exponent[0]]);
            row16(table, nibbles, left, out);
            exponent += 1;
            nibbles += 8;
        }
        for (int row = 0; row < 16; ++row) {
            const float input = in[face_row * 16 + row];
            const __m256 right = _mm256_set1_ps(input * kPow2.value[exponent[0]]);
            row16(table, nibbles, right, out + 16);
            exponent += 1;
            nibbles += 8;
        }
    }
}

struct Tile {
    int64_t place;   // bank << 40 | byte offset in the bank
    int32_t input;   // first value of this tile's input
    int32_t output;  // first value of this tile's output
};

struct Job {
    const Tile* tiles;
    const int32_t* starts;
    int32_t tasks;
    const uint8_t* const* banks;
    const float* in;
    float* out;
    int kind;  // 0 tiles, 1 activation
    float weight;
};

// Workers claim tasks from one shared counter. The caller waits and does no work, so its core stays free.
class Pool {
public:
    explicit Pool(const std::vector<int>& cores) {
        for (int core : cores) {
            threads.emplace_back([this, core] { work(core); });
        }
        ready.store(0);
    }
    int size() const { return static_cast<int>(threads.size()); }
    void run(const Job& next) {
        job = next;
        cursor.store(0, std::memory_order_relaxed);
        done.store(0, std::memory_order_relaxed);
        generation.fetch_add(1, std::memory_order_seq_cst);
        if (sleepers.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lock(sleep_mutex);
            wake.notify_all();
        }
        while (done.load(std::memory_order_acquire) != size()) {
            _mm_pause();
        }
    }

private:
    static int64_t now() {
        timespec t{};
        clock_gettime(CLOCK_MONOTONIC, &t);
        return t.tv_sec * 1'000'000'000 + t.tv_nsec;
    }
    void work(int core) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(core, &set);
        pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
        uint64_t seen = 0;
        for (;;) {
            const int64_t until = now() + spin_ns;
            int polls = 0;
            while (generation.load(std::memory_order_acquire) == seen) {
                _mm_pause();
                if (++polls == 64) {
                    polls = 0;
                    if (now() > until) {
                        sleep_until_next(seen);
                    }
                }
            }
            seen = generation.load(std::memory_order_acquire);
            execute();
            done.fetch_add(1, std::memory_order_release);
        }
    }
    // Blocks until a new job is published. The producer bumps the generation and then checks the sleeper
    // count; a worker bumps the count and then checks the generation, so one of them always sees the other.
    void sleep_until_next(uint64_t seen) {
        std::unique_lock<std::mutex> lock(sleep_mutex);
        sleepers.fetch_add(1, std::memory_order_seq_cst);
        wake.wait(lock, [&] { return generation.load(std::memory_order_seq_cst) != seen; });
        sleepers.fetch_sub(1, std::memory_order_seq_cst);
    }
    void execute() {
        const Job& j = job;
        for (;;) {
            const int task = cursor.fetch_add(1, std::memory_order_relaxed);
            if (task >= j.tasks) {
                return;
            }
            if (j.kind == 1) {
                float* first = j.out;
                float* second = j.out + 2304;
                const int begin = task * 64;
                for (int i = begin; i < begin + 64 && i < 2304; ++i) {
                    const float limited = first[i] < 10.0f ? first[i] : 10.0f;
                    const float swish = limited / (1.0f + std::exp(-limited));
                    const float bounded = second[i] < -10.0f ? -10.0f : (second[i] > 10.0f ? 10.0f : second[i]);
                    first[i] = swish * bounded * j.weight;
                }
                continue;
            }
            for (int index = j.starts[task]; index < j.starts[task + 1]; ++index) {
                const Tile& t = j.tiles[index];
                const uint8_t* tile = j.banks[t.place >> 40] + (t.place & ((int64_t{1} << 40) - 1));
                _mm_prefetch(reinterpret_cast<const char*>(tile) + 2 * kTileBytes, _MM_HINT_T0);
                tile_multiply(tile, j.in + t.input, j.out + t.output);
            }
        }
    }
    std::vector<std::thread> threads;
    std::atomic<uint64_t> generation{0};
    std::atomic<int> cursor{0};
    std::atomic<int> done{0};
    std::atomic<int> ready{0};
    std::atomic<int> sleepers{0};
    std::mutex sleep_mutex;
    std::condition_variable wake;
    Job job{};
};

Pool* pool = nullptr;

}  // namespace

extern "C" {

// One worker per listed core, kept for the life of the process.
void expert_pool(const int32_t* cores, int count) {
    if (pool == nullptr) {
        if (const char* spin_us = std::getenv("DS41_CPU_EXPERT_SPIN_US")) {
            spin_ns = std::atoll(spin_us) * 1000;
        }
        pool = new Pool(std::vector<int>(cores, cores + count));
    }
}

// out += weight * expert(x). x is 5120 values, hidden is scratch for 2 * 2304 values. Tile lists are in
// memory order; gate and up share one list, with up's outputs 2304 values on.
void expert_row(const float* x, float weight, const uint8_t* const* w01, const uint8_t* const* w2, const Tile* pair_tiles,
                const int32_t* pair_starts, int pair_tasks, const Tile* down_tiles, const int32_t* down_starts,
                int down_tasks, float* hidden, float* out) {
    std::memset(hidden, 0, 2 * 2304 * sizeof(float));
    pool->run(Job{pair_tiles, pair_starts, pair_tasks, w01, x, hidden, 0, 0.0f});
    pool->run(Job{nullptr, nullptr, 36, nullptr, nullptr, hidden, 1, weight});
    pool->run(Job{down_tiles, down_starts, down_tasks, w2, hidden, out, 0, 0.0f});
}
}
