#pragma once
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace mc {

// xoshiro256** (Blackman & Vigna) with splitmix64 seeding and a jump()
// function that advances the state by 2^128 steps, giving each OpenMP
// thread an independent, non-overlapping stream from one master seed.
class Xoshiro256 {
public:
    explicit Xoshiro256(uint64_t seed = 42) { seed_from(seed); }

    void seed_from(uint64_t seed) {
        uint64_t x = seed;
        for (auto& si : s_) {
            x += 0x9E3779B97F4A7C15ULL;
            uint64_t z = x;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            si = z ^ (z >> 31);
        }
        has_cached_ = false;
    }

    inline uint64_t next_u64() {
        const uint64_t result = rotl(s_[1] * 5, 7) * 9;
        const uint64_t t = s_[1] << 17;
        s_[2] ^= s_[0]; s_[3] ^= s_[1]; s_[1] ^= s_[2]; s_[0] ^= s_[3];
        s_[2] ^= t; s_[3] = rotl(s_[3], 45);
        return result;
    }

    // Uniform in (0,1): take the top 53 bits, never exactly 0.
    inline double uniform() {
        return ((next_u64() >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    }

    // Standard normal via the Marsaglia-Tsang ziggurat (128 layers): ~98% of
    // draws need one multiply and one compare; the tail falls back to the exact
    // exponential-rejection method. Replaces Box-Muller (log + sin + cos per pair).
    inline double normal() {
        const Ziggurat& z = *zig_;
        for (;;) {
            const uint64_t bits = next_u64();
            const int i = static_cast<int>(bits & 127);
            const int64_t j = static_cast<int64_t>(bits >> 8) - (1LL << 55);   // signed 56-bit
            const double x = j * z.w[i];
            if (std::abs(j) < z.k[i]) return x;
            if (i == 0) {                                   // tail
                double xx, yy;
                do { xx = -std::log(uniform()) / Ziggurat::R; yy = -std::log(uniform()); } while (yy + yy < xx * xx);
                return (j > 0) ? Ziggurat::R + xx : -Ziggurat::R - xx;
            }
            if (z.f[i] + uniform() * (z.f[i - 1] - z.f[i]) < std::exp(-0.5 * x * x)) return x;
        }
    }

    // Box-Muller kept for reference / testing.
    inline double normal_box_muller() {
        if (has_cached_) { has_cached_ = false; return cached_; }
        const double u1 = uniform(), u2 = uniform();
        const double r = std::sqrt(-2.0 * std::log(u1));
        const double th = 6.283185307179586 * u2;
        cached_ = r * std::sin(th);
        has_cached_ = true;
        return r * std::cos(th);
    }

    // Tables follow Marsaglia & Tsang (2000) "nor_setup", scaled to a signed
    // 56-bit integer (|j| < 2^55) instead of a 32-bit one.
    struct Ziggurat {
        static constexpr double R = 3.442619855899;
        static constexpr double V = 9.91256303526217e-3;
        double w[128], f[128];
        int64_t k[128];
        static const Ziggurat& instance() { static const Ziggurat z; return z; }
        Ziggurat() {
            const double m1 = static_cast<double>(1LL << 55);
            double dn = R, tn = R;
            const double q = V / std::exp(-0.5 * dn * dn);
            k[0] = static_cast<int64_t>((dn / q) * m1); k[1] = 0;
            w[0] = q / m1; w[127] = dn / m1;
            f[0] = 1.0; f[127] = std::exp(-0.5 * dn * dn);
            for (int i = 126; i >= 1; --i) {
                dn = std::sqrt(-2.0 * std::log(V / dn + std::exp(-0.5 * dn * dn)));
                k[i + 1] = static_cast<int64_t>((dn / tn) * m1);
                tn = dn;
                f[i] = std::exp(-0.5 * dn * dn);
                w[i] = dn / m1;
            }
        }
    };

    // Advance 2^128 steps.
    void jump() {
        static const uint64_t JUMP[] = {0x180ec6d33cfd0abaULL, 0xd5a61266f0c9392cULL,
                                        0xa9582618e03fc9aaULL, 0x39abdc4529b1661cULL};
        uint64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (uint64_t jv : JUMP)
            for (int b = 0; b < 64; ++b) {
                if (jv & (1ULL << b)) { s0 ^= s_[0]; s1 ^= s_[1]; s2 ^= s_[2]; s3 ^= s_[3]; }
                next_u64();
            }
        s_[0] = s0; s_[1] = s1; s_[2] = s2; s_[3] = s3;
        has_cached_ = false;
    }

private:
    static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    uint64_t s_[4];
    const Ziggurat* zig_ = &Ziggurat::instance();
    bool has_cached_ = false;
    double cached_ = 0.0;
};

}  // namespace mc
