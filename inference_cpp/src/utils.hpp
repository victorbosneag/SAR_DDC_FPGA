//
// Created by victorbosneag on 11/18/26.
//

#ifndef SAR_DDC_FPGA_UTILS_HPP
#define SAR_DDC_FPGA_UTILS_HPP

#include <fstream>
#include <nlohmann/json.hpp>
#include <filesystem>

namespace utils::jsonio {
    void save(const nlohmann::json& j, std::ostream& out, int indent = 2);
    void save(const nlohmann::json& j, const std::filesystem::path& p, int indent = 2);

    nlohmann::json load(std::istream& in);
    nlohmann::json load(const std::filesystem::path& p);
}

#endif //SAR_DDC_FPGA_UTILS_HPP