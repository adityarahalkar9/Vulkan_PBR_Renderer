#pragma once

#include <glm/glm.hpp>
#include <limits>

namespace vpbr {
    struct Bounds {
        glm::vec3 low{std::numeric_limits<float>::max()};
        glm::vec3 high{std::numeric_limits<float>::lowest()};

        void include(glm::vec3 p) {
            low = glm::min(low, p);
            high = glm::max(high, p);
        }
    };

    // A convex box is outside when all its corners fail the same clip plane.
    inline bool visibleInClip(const glm::mat4& clip, const Bounds& box) {
        unsigned common = 63;
        for(unsigned i = 0; i < 8 && common; ++i) {
            const glm::vec4 p = clip * glm::vec4(i & 1 ? box.high.x : box.low.x,
                                                 i & 2 ? box.high.y : box.low.y,
                                                 i & 4 ? box.high.z : box.low.z, 1);
            unsigned outside = (p.x < -p.w) | ((p.x > p.w) << 1) |
                ((p.y < -p.w) << 2) | ((p.y > p.w) << 3) |
                ((p.z < 0) << 4) | ((p.z > p.w) << 5);
            common &= outside;
        }
        return common == 0;
    }
}
