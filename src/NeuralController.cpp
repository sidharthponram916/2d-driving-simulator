#include "NeuralController.h"
#include "Vehicle.h"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace features {

std::vector<double> encode(const Observation& o) {
    const double dx = o.targetX - o.x;
    const double dy = o.targetY - o.y;
    const double dist = std::hypot(dx, dy);
    const double alpha = std::remainder(std::atan2(dy, dx) - o.heading, 2.0 * std::numbers::pi);
    return {dist / (dist + 10.0), std::sin(alpha), std::cos(alpha), o.speed / 20.0};
}

std::vector<double> encodeControl(const Control& c) {
    const double a = c.accel >= 0 ? c.accel / Vehicle::kMaxAccel : c.accel / Vehicle::kMaxBrake;
    return {c.steering / Vehicle::kMaxSteering, a};
}

Control decodeControl(const std::vector<double>& y) {
    const double s = std::clamp(y[0], -1.0, 1.0);
    const double a = std::clamp(y[1], -1.0, 1.0);
    return {s * Vehicle::kMaxSteering, a >= 0 ? a * Vehicle::kMaxAccel : a * Vehicle::kMaxBrake};
}

} 

Control NeuralController::act(const Observation& obs) {
    return features::decodeControl(net_.forward(features::encode(obs)));
}
