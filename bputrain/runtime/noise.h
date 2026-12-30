// The random bits for Dropout. tests/check_noise.py has the same in numpy.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

// splitmix64: mix(key + kGolden), mix(key + 2 * kGolden), ... are random numbers
constexpr uint64_t kGolden = 0x9e3779b97f4a7c15;
inline uint64_t mix(uint64_t z) {
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9;
  z = (z ^ (z >> 27)) * 0x94d049bb133111eb;
  return z ^ (z >> 31);
}

// 64 bits, each 1 with a probability of keep / 2^32: whether a random number is less than keep, for 64 of them at once, from
// their highest binary digits on until all are decided
inline uint64_t random_bits(uint64_t key, uint32_t keep) {
  uint64_t less = 0, open = ~uint64_t{0};
  for (int k = 31; k >= 0 && open; k--) {
    const uint64_t digits = mix(key += kGolden);
    if (keep >> k & 1) less |= open & ~digits, open &= digits;
    else open &= ~digits;
  }
  return less;
}

// The input noise of grad.hbm for one core. masks: the length of each of its parts, in int16 numbers, and the probability of
// a 1. Every seed, step, core and part has numbers of its own.
inline void fill_noise(uint64_t *to, const std::vector<double> &masks, uint64_t seed, uint64_t step, int core) {
  for (size_t p = 0; p < masks.size() / 2; p++) {
    const int64_t n = masks[2 * p] / 4;
    const uint32_t keep = std::min(std::round(masks[2 * p + 1] * 4294967296.0), 4294967295.0);
    const uint64_t key = mix(mix(mix(mix(seed) + step) + core) + p);
    for (int64_t i = 0; i < n; i++) *to++ = random_bits(key + 32 * i * kGolden, keep);
  }
}
