#pragma once

#include <numbers>

class Vehicle {
public:
    // Physical actuator limits. setControls() clamps commands to these.
    static constexpr double kMaxSteering = 30.0 * std::numbers::pi / 180.0;  // rad
    static constexpr double kMaxAccel = 3.0;                                 // m/s^2
    static constexpr double kMaxBrake = 5.0;                                 // m/s^2 (deceleration)

    // heading and steeringAngle are in radians; wheelbase is in meters.
    Vehicle(double x, double y, double speed, double accel,
            double heading, double steeringAngle, double wheelbase);

    // Apply new driver commands; values are clamped to the actuator limits.
    void setControls(double steeringAngle, double accel);

    void update(double dt);
    void printState() const;

    double x() const { return x_; }
    double y() const { return y_; }
    double speed() const { return speed_; }
    double heading() const { return heading_; }
    double steeringAngle() const { return steeringAngle_; }
    double accel() const { return accel_; }
    double wheelbase() const { return wheelbase_; }

private:
    double x_;
    double y_;
    double speed_;
    double accel_;
    double heading_;
    double steeringAngle_;  // front-wheel angle relative to the car body (rad)
    double wheelbase_;      // distance between front and rear axles (m)
};
