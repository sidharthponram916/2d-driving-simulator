#pragma once

#include "Controller.h"
#include "NeuralNet.h"

#include <string>
#include <vector>

// Converts between raw observations/controls and the normalized vectors the
// network works with. Shared by training and inference so they never drift apart.
namespace features {

constexpr int kNumInputs = 4;
constexpr int kNumOutputs = 2;

// [ d/(d+10), sin(bearing error), cos(bearing error), speed/20 ]
// Everything is relative to the car, so the network doesn't need to learn
// that "target 10 m ahead" means the same thing everywhere on the map.
std::vector<double> encode(const Observation& obs);

// Control -> roughly [-1, 1] targets, and back.
std::vector<double> encodeControl(const Control& c);
Control decodeControl(const std::vector<double>& y);

}  // namespace features

// Driver that uses a trained MLP to choose steering and acceleration.
class NeuralController : public Controller {
public:
    explicit NeuralController(MLP net) : net_(std::move(net)) {}
    Control act(const Observation& obs) override;

private:
    MLP net_;
};
