#include "core/options.h"
#include "utils/utf8_path.h"
#include <algorithm>
#include <charconv>
#include <bit>
#include <cmath>
#include <stdexcept>
#include <string>

namespace vpbr {
    namespace {
        template<class T> T number(std::string_view text, T low, T high) {
            T value{};
            auto [end, err] = std::from_chars(text.data(), text.data() + text.size(), value);
            if(err != std::errc{} || end != text.data() + text.size() || !(value >= low && value <= high))
                throw std::invalid_argument("Invalid numeric argument: " + std::string(text));
            return value;
        }
    }

    Options parseOptions(int argc, char* argv[]) {
        Options options;
        for(int i = 1; i < argc; ++i) {
            std::string_view key(argv[i]);
            auto next = [&]() -> std::string_view {
                if(++i >= argc || !*argv[i]) throw std::invalid_argument("Missing value for " + std::string(key));
                return argv[i];
                };
            auto size = [&]() { return number<int>(next(), 1, 16384); };
            auto frame = [&]() { return number<uint32_t>(next(), 1, UINT32_MAX); };
            if(key == "--help" || key == "-h") options.help = true;
            else if(key == "--model") options.model = utf8Path(next());
            else if(key == "--size") { options.width = size(); options.height = size(); }
            else if(key == "--shadow-size") {
                options.shadowSize = number<uint32_t>(next(), 256, 4096);
                if(!std::has_single_bit(options.shadowSize)) throw std::invalid_argument("Shadow size must be a power of two");
            }
            else if(key == "--present") {
                auto mode = next();
                if(mode == "fifo") options.present = Presentation::Fifo;
                else if(mode == "mailbox") options.present = Presentation::Mailbox;
                else if(mode == "immediate") options.present = Presentation::Immediate;
                else throw std::invalid_argument("Unknown present mode");
            }
            else if(key == "--environment") options.environment = utf8Path(next());
            else if(key == "--env-intensity") options.environmentIntensity = number<float>(next(), 0, 16);
            else if(key == "--frames") options.frames = frame();
            else if(key == "--capture") options.capture = utf8Path(next());
            else if(key == "--resize-at") options.resize = Resize{frame(), size(), size()};
            else if(key == "--exposure") options.exposure = number<float>(next(), -8, 8);
            else if(key == "--no-shadows") options.shadows = false;
            else if(key == "--require-validation") options.validation = true;
            else if(key == "--view") {
                auto it = std::ranges::find(views, next());
                if(it == views.end()) throw std::invalid_argument("Unknown material view");
                options.view = static_cast<int>(it - views.begin());
            }
            else throw std::invalid_argument("Unknown argument: " + std::string(key));
        }
        if(!options.capture.empty() && !options.frames) options.frames = 1;
        if(options.resize && options.frames && options.resize->frame >= options.frames)
            throw std::invalid_argument("Resize frame must precede the last frame");
        return options;
    }
}
