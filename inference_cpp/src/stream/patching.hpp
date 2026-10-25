//
// Created by victorbosneag on 10/23/26.
//

#ifndef SAR_DDC_FPGA_PATCHING_HPP
#define SAR_DDC_FPGA_PATCHING_HPP
#include <cstring>
#include <vector>

namespace ddc {
    // Patch top-left offsets along one axis: stride-spaced from 0, with the LAST patch snapped to
    // (dim - P) so the FULL extent is covered — no dropped edge sliver. Returns {} if dim < P (caller
    // throws). This snap rule is the single source of truth; the host stitcher mirrors it exactly
    // (docs/onboard_pipeline.md §10 "grid rule").
    inline std::vector<int> make_offsets(size_t dim, int P, int stride) {
        const int d = static_cast<int>(dim);
        if (d < P) return {};
        std::vector<int> offs;
        for (int o = 0; o + P <= d; o += stride) offs.push_back(o);
        if (offs.back() != d - P) offs.push_back(d - P);  // snap last patch flush to the edge
        return offs;
    }

    // Copy the [P,P,2] window at (base_row, c0) out of a [.,W,2] source into dst.
    inline void fill_patch(float* dst, const float* src, size_t base_row, size_t c0, int P, size_t W) {
        for (int i = 0; i < P; ++i) {
            const float* row = src + ((base_row + i) * W + c0) * 2;
            std::memcpy(dst + static_cast<size_t>(i) * P * 2, row,
                        static_cast<size_t>(P) * 2 * sizeof(float));
        }
    }

}

#endif //SAR_DDC_FPGA_PATCHING_HPP