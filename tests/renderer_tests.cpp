#include "core/options.h"
#include "scene/visibility.h"
#include <glm/gtc/matrix_transform.hpp>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
    void check(bool value, const char* message) {
        if(!value) throw std::runtime_error(message);
    }
    vpbr::Options parse(std::vector<std::string> args) {
        std::vector<char*> argv;
        for(auto& item : args) argv.push_back(item.data());
        return vpbr::parseOptions(static_cast<int>(argv.size()), argv.data());
    }
}

int main() {
    using namespace vpbr;
    try {
        const glm::mat4 identity(1);
        check(visibleInClip(identity, {{-.2f,-.2f,.1f},{.2f,.2f,.5f}}), "inside box");
        check(visibleInClip(identity, {{-3,-3,-3},{3,3,3}}), "enclosing box");
        check(!visibleInClip(identity, {{-1,-1,-1},{1,1,-.01f}}), "Vulkan near plane");
        check(!visibleInClip(identity, {{2,-1,0},{3,1,1}}), "outside right plane");
        check(visibleInClip(identity, {{1,-1,1},{2,1,2}}), "touching clip boundary");
        auto projection = glm::perspective(glm::radians(60.f), 1.f, .1f, 10.f);
        check(!visibleInClip(projection, {{-1,-1,1},{1,1,2}}), "behind camera");
        check(visibleInClip(projection, {{-.5f,-.5f,-2},{.5f,.5f,-1}}), "front of camera");
        auto o = parse({"viewer","--capture","frame.ppm","--view","roughness","--exposure","-1.5"});
        check(o.frames == 1 && o.view == 4 && o.exposure == -1.5f, "capture options");
        for(auto args : std::vector<std::vector<std::string>>{
            {"app","--frames","0"},{"app","--size","2"},{"app","--exposure","nan"},{"app","--unknown"},
            {"app","--size","64x","64"},{"app","--frames","4294967296"},{"app","--view","?"}}) {
            bool rejected = false;
            try { parse(args); }
            catch(const std::invalid_argument&) { rejected = true; }
            check(rejected, "invalid option accepted");
        }
    }
    catch(const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
