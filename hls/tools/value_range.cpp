// Prints the value range of the tables in src/gen/eb_tables.hpp.
#include <cstdio>

#include "../src/gen/eb_tables.hpp"
#include "value_range.hpp"

int main() {
    const std::string range = get_value_range(eb_tables::kLut, eb_tables::kOffset);
    std::printf("%s: %s\n", eb_tables::kModelName, range.c_str());
    return 0;
}
