#pragma once
#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string_view>

namespace vpbr {
    inline constexpr std::array<std::string_view, 7> views{
        "lit", "albedo", "normal", "metallic", "roughness", "occlusion", "shadow"};
    enum class Presentation { Mailbox, Fifo, Immediate };
    struct Resize {
        uint32_t frame;
        int width, height;
    };
    struct Options {
        std::filesystem::path model, capture, environment;
        int width = 1600, height = 900, view = 0;
        float exposure = 0, environmentIntensity = 1;
        uint32_t frames = 0, shadowSize = 2048;
        Presentation present = Presentation::Mailbox;
        bool shadows = true, validation = false, help = false;
        std::optional<Resize> resize;
    };
    Options parseOptions(int argc, char* argv[]);
    inline constexpr char usage[] =
        "VulkanPBR [--model FILE] [--size W H] [--frames N] [--capture FILE.ppm]\n"
        "          [--view lit|albedo|normal|metallic|roughness|occlusion|shadow]\n"
        "          [--present fifo|mailbox|immediate] [--shadow-size 256|512|1024|2048|4096]\n"
        "          [--environment panorama.hdr] [--env-intensity 0..16]\n"
        "          [--exposure EV] [--no-shadows] [--require-validation]\n"
        "          [--resize-at FRAME W H] [--help]\n";
}
