#pragma once

class Vehicle;

// Everything a driving policy is allowed to see.
struct Observation {
    double x;
    double y;
    double heading;  // rad
    double speed;    // m/s
    double targetX;
    double targetY;
};

// What a driving policy outputs.
struct Control {
    double steering;  // rad
    double accel;     // m/s^2 (negative = braking)
};

Observation observe(const Vehicle& car, double targetX, double targetY);

// Interface for any driver: hand-written, neural network, RL agent, ...
class Controller {
public:
    virtual ~Controller() = default;
    virtual Control act(const Observation& obs) = 0;
};
