// Writes <out_dir>/eb_tables_<model>.hpp, plus <out_dir>/eb_tables.hpp which includes it.
// Usage: gen_eb_tables <model_dir> <out_dir> <out_fix>   (out_fix: g_a output fix_point)

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/eb_types.hpp"
#include "entropy_models.hpp"
#include "value_range.hpp"

namespace fs = std::filesystem;


/// TODO tables that need to be precomputed
/// 1. enc_table[256][27], indexed [c][value] (contents that are needed for rANS, scale_bits = 16)
///    Valid for value = 0 .. max_value[c]; zero-fill the rest of each row.
///     1.1 rcp_freq   ap_uint<80>         Rans64EncSymbol.rcp_freq << (15 - rcp_shift); 2^79 if freq == 1
///     1.2 start      uint16_t (16 bits)  cumulative frequency, 0 .. 65535
///     1.3 freq       uint16_t (16 bits)  1 .. 65535
/// 2. offset[256]     int8_t   (8 bits, signed)  per channel offset
/// 3. max_value[256]  uint8_t  (5 bits)          per channel escape symbol, cdf_length[c] - 2
/// 4. lut[256][256]   int16_t  (signed)          for quantization, indexed [c][q + 128]
///    lut[c][q + 128] = round_half_to_even(float32(q × 2^-out_fix) − median[c])


namespace {

void require(bool ok, const std::string &what) {
    if (!ok) throw std::runtime_error("gen_eb_tables: " + what);
}

/// Range check before storing a value in a narrower table field.
int64_t checked(int64_t v, int64_t lo, int64_t hi, const char *name, int c) {
    require(v >= lo && v <= hi,
            std::string(name) + " = " + std::to_string(v) + " out of range [" + std::to_string(lo) +
            ", " + std::to_string(hi) + "] in channel " + std::to_string(c));
    return v;
}

/// Writes `{ f(0), f(1), ... }` with `per_line` items on each line.
template <typename F>
void write_list(std::ostream &os, int n, int per_line, F write_item) {
    os << '{';
    for (int i = 0; i < n; ++i) {
        if (i % per_line == 0) os << "\n    ";
        write_item(i);
        os << (i + 1 < n ? "," : "");
        if (i + 1 < n && (i + 1) % per_line != 0) os << ' ';
    }
    os << "\n}";
}

void write_entry(std::ostream &os, const EncEntry &e) {
    // Cast the ap_uint fields so they print as plain integers.
    os << "{ap_uint<80>(\"" << e.rcp_freq.to_string(16, false) << "\"), " << e.start << ", "
       << e.freq << '}';
}

/// Writes each line of `text` as a // comment.
void write_comment(std::ostream &os, const std::string &text) {
    std::istringstream lines(text);
    for (std::string line; std::getline(lines, line);) {
        os << (line.empty() ? "//" : "// ") << line << '\n';
    }
}

std::string read_text_file(const fs::path &path) {
    std::ifstream file(path);
    require(file.is_open(), "cannot open " + path.string());
    std::ostringstream text;
    text << file.rdbuf();
    require(!text.str().empty(), path.string() + " is empty or unreadable");
    return text.str();
}

void write_disclaimer(std::ostream &os, const std::string &disclaimer) {
    write_comment(os, disclaimer);
}

void write_preamble(std::ostream &os) {
    os << "#pragma once\n\n"
       << "#include \"../eb_types.hpp\"\n\n"
       << "namespace eb_tables {\n\n";
}

void write_metadata(std::ostream &os, const std::string &model_name, int out_fix) {
    os << "static const char kModelName[] = \"" << model_name << "\";\n";
    write_comment(os, "kLut is only valid for a DPU output tensor with this fix_point.");
    os << "static constexpr int kOutFix = " << out_fix << ";\n\n";
}

void write_enc_table(std::ostream &os, const EbTables &t) {
    write_comment(os, "[channel][value]: {rcp_freq, start, freq}");
    os << "static const EncEntry kEncTable[EbTables::kChannels][EbTables::kValues] = ";
    write_list(os, EbTables::kChannels, 1, [&](int c) {
        write_list(os, EbTables::kValues, 1, [&](int v) { write_entry(os, t.enc_table[c][v]); });
    });
    os << ";\n\n";
}

void write_offsets(std::ostream &os, const EbTables &t) {
    write_comment(os, "[channel]");
    os << "static const ap_int<8> kOffset[EbTables::kChannels] = ";
    write_list(os, EbTables::kChannels, 16, [&](int c) { os << static_cast<int>(t.offset[c]); });
    os << ";\n\n";
}

void write_max_values(std::ostream &os, const EbTables &t) {
    write_comment(os, "[channel]: escape symbol");
    os << "static const ap_uint<5> kMaxValue[EbTables::kChannels] = ";
    write_list(os, EbTables::kChannels, 16,
               [&](int c) { os << static_cast<unsigned>(t.max_value[c]); });
    os << ";\n\n";
}

void write_lut(std::ostream &os, const EbTables &t) {
    write_comment(os, "[channel][q + 128]");
    os << "static const int16_t kLut[EbTables::kChannels][EbTables::kLutSize] = ";
    write_list(os, EbTables::kChannels, 1, [&](int c) {
        write_list(os, EbTables::kLutSize, 16, [&](int i) { os << t.lut[c][i]; });
    });
    os << ";\n\n";
}

void write_epilogue(std::ostream &os) {
    os << "} // namespace eb_tables\n";
}

/// Emits the tables as separate const arrays, so each can become its own ROM.
void write_tables(std::ostream &os, const EbTables &t, const std::string &disclaimer,
                  const std::string &model_name, int out_fix) {
    write_disclaimer(os, disclaimer);
    write_comment(os, "NOTE " + get_value_range(t.lut, t.offset));
    write_preamble(os);
    write_metadata(os, model_name, out_fix);
    write_enc_table(os, t);
    write_offsets(os, t);
    write_max_values(os, t);
    write_lut(os, t);
    write_epilogue(os);
}

} // namespace


/// out_fix: fix_point of the DPU tensor that feeds the entropy coder (g_a output).
std::unique_ptr<EbTables> compute_tables(const fs::path &params_dir, int out_fix) {
    constexpr int C = EbTables::kChannels;

    ddc::EntropyBottleneck eb;
    eb.load_params(params_dir);
    require(eb.channels() == C,
            "model has " + std::to_string(eb.channels()) + " channels, expected " + std::to_string(C));

    const auto &cdf_lengths = eb.cdf_lengths();
    const auto &offsets = eb.offsets();
    const auto &medians = eb.medians();
    const auto &syms = eb.enc_syms();
    const auto &row_offsets = eb.enc_row_offsets();

    // Value-initialised: unused enc_table entries stay zero. Heap, as it is large.
    auto tables = std::make_unique<EbTables>();

    // Same expression as the output scale in dpu_runners.cpp.
    const float scale = std::pow(2.0f, -static_cast<float>(out_fix));

    for (int c = 0; c < C; ++c) {
        // cdf_length - 1 symbols per channel: at least 1, at most one table row
        checked(cdf_lengths[c], 2, EbTables::kValues + 1, "cdf_length", c);
        const int max_value = cdf_lengths[c] - 2;
        tables->max_value[c] = checked(max_value, 0, 31, "max_value", c);
        tables->offset[c] = checked(offsets[c], -128, 127, "offset", c);

        for (int v = 0; v <= max_value; ++v) {
            const Rans64EncSymbol &src = syms[row_offsets[c] + v];
            EncEntry &dst = tables->enc_table[c][v];
            // q = (x * rcp_freq) >> 79 is then a fixed slice. freq == 1 has no 64-bit reciprocal:
            // 2^79 gives q = x exactly.
            checked(src.rcp_shift, 0, 15, "rcp_shift", c);
            dst.rcp_freq = (src.freq == 1) ? (ap_uint<80>(1) << 79)
                                           : (ap_uint<80>(src.rcp_freq) << (15 - src.rcp_shift));
            dst.freq = checked(src.freq, 1, UINT16_MAX, "freq", c);
            // Rans64EncSymbol only stores bias, which is start (freq >= 2) or start + M - 1
            // (freq == 1, see Rans64EncSymbolInit), with M = 1 << 16.
            const int64_t start = (src.freq == 1) ? int64_t{src.bias} - (UINT16_MAX) : int64_t{src.bias};
            dst.start = checked(start, 0, UINT16_MAX, "start", c);
        }

        require(std::isfinite(medians[c]), "non-finite median in channel " + std::to_string(c));
        for (int i = 0; i < EbTables::kLutSize; ++i) {
            const int q = i - EbTables::kLutSize / 2;

            const float z = static_cast<float>(q) * scale;
            const float diff = z - medians[c];
            tables->lut[c][i] = checked(ddc::round_half_to_even(diff), INT16_MIN, INT16_MAX, "lut", c);
        }
    }

    return tables;
}

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "usage: gen_eb_tables <model_dir> <out_dir> <out_fix>\n";
        return 1;
    }

    try {
        const fs::path model_dir = fs::canonical(argv[1]);
        const fs::path out_dir = argv[2];
        const std::string model_name = model_dir.filename().string();
        const std::string header_name = "eb_tables_" + model_name + ".hpp";

        size_t used = 0;
        const int out_fix = std::stoi(argv[3], &used);
        require(used == std::string(argv[3]).size(), "out_fix is not an integer");

        // Compute first, so a bad model leaves no partial output behind.
        const auto eb = compute_tables(model_dir / "entropy_params", out_fix);

        const std::string disclaimer = read_text_file(EB_DISCLAIMER_FILE);

        fs::create_directories(out_dir);

        std::ofstream tables(out_dir / header_name);
        write_tables(tables, *eb, disclaimer, model_name, out_fix);
        tables.close();
        require(!tables.fail(), "cannot write " + (out_dir / header_name).string());

        // Written last, so it only ever points at a complete header.
        std::ofstream forwarder(out_dir / "eb_tables.hpp");
        forwarder << "#pragma once\n"
                  << "#include \"" << header_name << "\"\n";
        forwarder.close();
        require(!forwarder.fail(), "cannot write " + (out_dir / "eb_tables.hpp").string());
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
