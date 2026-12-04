#pragma once

#include "Controller.h"

// Hand-written "teacher" driver used to generate training data.
//  - Steering: pure-pursuit-style geometry toward the target.
//  - Speed: cruise at maxSpeed, slow down when approaching the target or
//    when the target is off to the side / behind.
class ExpertController : public Controller {
public:
    explicit ExpertController(double wheelbase, double maxSpeed = 15.0);
    Control act(const Observation& obs) override;

private:
    double wheelbase_;
    double maxSpeed_;
};
