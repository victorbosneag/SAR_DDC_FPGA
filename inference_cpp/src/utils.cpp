//
// Created by victorbosneag on 11/18/26.
//

#include "utils.hpp"

#include <stdexcept>


namespace utils::jsonio {
    void save(const nlohmann::json& j, std::ostream& out, int indent) {
        out << j.dump(indent) << '\n';
    }
    void save(const nlohmann::json& j, const std::filesystem::path& p, int indent) {
        std::ofstream f(p);
        if (!f) throw std::runtime_error("cannot open " + p.string());
        save(j, f, indent);
        f.flush();
        if (!f) throw std::runtime_error("write failed: " + p.string());
    }

    nlohmann::json load(std::istream &in) {
        return nlohmann::json::parse(in);
    }
    nlohmann::json load(const std::filesystem::path &p) {
        std::ifstream f(p);
        if (!f) throw std::runtime_error("cannot open " + p.string());
        return load(f);
    }


}
