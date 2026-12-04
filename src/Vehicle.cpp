#include "Vehicle.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <numbers>

Vehicle::Vehicle(double x, double y, double speed, double accel,
                 double heading, double steeringAngle, double wheelbase)
    : x_(x), y_(y), speed_(speed), accel_(accel), heading_(heading),
      steeringAngle_(steeringAngle), wheelbase_(wheelbase) {}

void Vehicle::setControls(double steeringAngle, double accel) {
    steeringAngle_ = std::clamp(steeringAngle, -kMaxSteering, kMaxSteering);
    accel_ = std::clamp(accel, -kMaxBrake, kMaxAccel);
}

void Vehicle::update(double dt) {
    const double headingRate = (speed_ / wheelbase_) * std::tan(steeringAngle_);

    x_ += speed_ * std::cos(heading_) * dt;
    y_ += speed_ * std::sin(heading_) * dt;
    heading_ += headingRate * dt;

    heading_ = std::remainder(heading_, 2.0 * std::numbers::pi);

    speed_ += accel_ * dt;
    if (speed_ < 0) {
        speed_ = 0;
    }
}

void Vehicle::printState() const {
    std::cout << "Position: (" << x_ << ", " << y_ << ")"
              << " | Speed: " << speed_ << " m/s"
              << " | Accel: " << accel_ << " m/s^2"
              << " | Heading: " << heading_ * 180.0 / std::numbers::pi << " deg\n";
}
