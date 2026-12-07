#pragma once
#include <filesystem>
#include <string>
#include <string_view>

namespace vpbr {
    inline std::filesystem::path utf8Path(std::string_view bytes) {
        return std::filesystem::path(std::u8string(bytes.begin(), bytes.end()));
    }
}
