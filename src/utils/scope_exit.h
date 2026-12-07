#pragma once

#include <utility>

namespace vpbr {
    template<class F>
    class ScopeExit {
    public:
        explicit ScopeExit(F action) : action(std::move(action)) {}
        ScopeExit(const ScopeExit&) = delete;
        ScopeExit& operator=(const ScopeExit&) = delete;
        ~ScopeExit() { action(); }

    private:
        F action;
    };
}
