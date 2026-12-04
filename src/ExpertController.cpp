#include "ExpertController.h"
#include "Vehicle.h"

#include <algorithm>
#include <cmath>
#include <numbers>

ExpertController::ExpertController(double wheelbase, double maxSpeed)
    : wheelbase_(wheelbase), maxSpeed_(maxSpeed) {}

Control ExpertController::act(const Observation& o) {
    const double dx = o.targetX - o.x;
    const double dy = o.targetY - o.y;
    const double dist = std::hypot(dx, dy);
    const double alpha = std::remainder(std::atan2(dy, dx) - o.heading, 2.0 * std::numbers::pi);

    const double steering = std::clamp(
        std::atan2(2.0 * wheelbase_ * std::sin(alpha), dist * std::cos(alpha)),
        -Vehicle::kMaxSteering, Vehicle::kMaxSteering);

    const double comfortDecel = 2.0;
    const double alignment = 0.4 + 0.6 * std::max(std::cos(alpha), 0.0);
    const double targetSpeed =
        std::min(maxSpeed_, std::sqrt(2.0 * comfortDecel * dist)) * alignment;

    const double accel = std::clamp(1.5 * (targetSpeed - o.speed),
                                    -Vehicle::kMaxBrake, Vehicle::kMaxAccel);
    return {steering, accel};
}
