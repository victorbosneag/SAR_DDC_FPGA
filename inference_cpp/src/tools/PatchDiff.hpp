//
// Created by victorbosneag on 10/25/26.
//

#ifndef SAR_DDC_FPGA_PATCHDIFF_HPP
#define SAR_DDC_FPGA_PATCHDIFF_HPP
#include <cstdint>
#include <vector>

namespace ddc {

    struct Diff {
        std::vector<float> float_diff;
        std::vector<uint32_t> bit_diff;
    };

    class PatchDiff {
    public:
        PatchDiff(const std::vector<float>& patch1, const std::vector<float>& patch2);
        Diff get_diffs(){ return diffs; }
        void print_diff_stats() const;
        int print_bit_diffs() const;
    private:
        Diff diffs;
    };
} // ddc

#endif //SAR_DDC_FPGA_PATCHDIFF_HPP