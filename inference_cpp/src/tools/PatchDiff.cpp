//
// Created by victorbosneag on 10/25/26.
//

#include "PatchDiff.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <type_traits>

namespace ddc {
    namespace {
        template <typename To, typename From>
        To bit_cast_compat(const From& src) noexcept {
            static_assert(sizeof(To) == sizeof(From), "size mismatch");
            static_assert(std::is_trivially_copyable<To>::value, "To not trivially copyable");
            static_assert(std::is_trivially_copyable<From>::value, "From not trivially copyable");
            To dst;
            std::memcpy(&dst, &src, sizeof(To));
            return dst;
        }
    }

    PatchDiff::PatchDiff(const std::vector<float> &patch1, const std::vector<float> &patch2) {
        if (patch1.size() != patch2.size()) {
            throw std::runtime_error("Patch sizes must match!");
        }
        int N = patch1.size();
        std::vector<float> diff(N);
        std::vector<uint32_t> xor_diff(N);
        for (int i=0; i<N; i++) {
            diff[i] = patch2[i] - patch1[i];
            xor_diff[i] = bit_cast_compat<uint32_t>(patch1[i]) ^ bit_cast_compat<uint32_t>(patch2[i]);
        }
        diffs = Diff{
            diff,
            xor_diff
        };
    }
    void PatchDiff::print_diff_stats() const {
        const std::vector<float>& v = diffs.float_diff;
        double mn = v[0], mx = v[0], sum = 0.0;
        for (const float x : v) {
            mn = std::min(mn, (double)x);
            mx = std::max(mx, (double)x);
            sum += x;
        }
        const double mean = sum / v.size();
        double sq = 0.0;
        for (float x : v) {
            sq += (x - mean) * (x - mean);
        }
        const double std_dev = std::sqrt(sq / v.size());
        std::printf("min=%g max=%g avg=%g std=%g\n", mn, mx, mean, std_dev);
    }
    int PatchDiff::print_bit_diffs() const {
        const std::vector<uint32_t>& v = diffs.bit_diff;
        size_t cnt = 0;
        for (auto x : v) {
            if (x != 0) {
                cnt++;
            }
        }
        std::printf("bit diffs=%ld\n", cnt);
        return cnt;
    }


} // ddc