#pragma once

#include "Controller.h"
#include "Vehicle.h"

#include <functional>

struct EpisodeResult {
    bool reached = false;
    double time = 0.0;       // seconds until reaching (or timeout)
    double finalDistance = 0.0;
};

struct EpisodeConfig {
    double dt = 0.05;
    double maxTime = 60.0;
    double goalTolerance = 1.5;  // meters
};

// Drive `car` with `controller` until it gets within goalTolerance of the
// target or time runs out. onStep (optional) is called after every step.
EpisodeResult runEpisode(Vehicle& car, Controller& controller,
                         double targetX, double targetY,
                         const EpisodeConfig& cfg = {},
                         const std::function<void(const Vehicle&, double)>& onStep = {});
