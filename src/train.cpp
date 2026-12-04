// Trains a neural-network driver by imitation learning (behavior cloning):
//   1. sample many random driving situations
//   2. ask the ExpertController what it would do in each one
//   3. train an MLP to reproduce those commands
//   4. test the MLP in closed loop against the simulator
//
// Usage: ./train [output_model_path]   (default: model.txt)

#include "ExpertController.h"
#include "NeuralController.h"
#include "NeuralNet.h"
#include "Simulation.h"
#include "Vehicle.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr double kWheelbase = 2.5;
constexpr double kPi = std::numbers::pi;

struct Dataset {
    std::vector<std::vector<double>> X, Y;
};

Dataset generateData(std::size_t n, ExpertController& expert, std::mt19937& rng) {
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::uniform_real_distribution<double> angle(-kPi, kPi);
    std::uniform_real_distribution<double> pos(-100.0, 100.0);
    std::uniform_real_distribution<double> speed(0.0, 18.0);

    Dataset d;
    d.X.reserve(n);
    d.Y.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double u = u01(rng);
        const double dist = 0.5 + 99.5 * u * u;
        const double bearing = angle(rng);

        Observation o;
        o.x = pos(rng);
        o.y = pos(rng);
        o.heading = angle(rng);
        o.speed = speed(rng);
        o.targetX = o.x + dist * std::cos(o.heading + bearing);
        o.targetY = o.y + dist * std::sin(o.heading + bearing);

        d.X.push_back(features::encode(o));
        d.Y.push_back(features::encodeControl(expert.act(o)));
    }
    return d;
}

struct EvalStats {
    int reached = 0;
    double totalTime = 0.0;
};

EvalStats evaluateClosedLoop(Controller& controller, int episodes, std::uint32_t seed) {
    std::mt19937 rng(seed);  
    std::uniform_real_distribution<double> angle(-kPi, kPi);
    std::uniform_real_distribution<double> dist(10.0, 60.0);
    std::uniform_real_distribution<double> speed(0.0, 10.0);

    EvalStats stats;
    for (int e = 0; e < episodes; ++e) {
        Vehicle car(0, 0, speed(rng), 0, angle(rng), 0, kWheelbase);
        const double d = dist(rng), b = angle(rng);
        const auto r = runEpisode(car, controller, d * std::cos(b), d * std::sin(b));
        if (r.reached) {
            ++stats.reached;
            stats.totalTime += r.time;
        }
    }
    return stats;
}

void printStats(const char* name, const EvalStats& s, int episodes) {
    std::printf("  %-8s reached %3d/%d (%.1f%%), avg time %.2f s\n", name, s.reached, episodes,
                100.0 * s.reached / episodes, s.reached ? s.totalTime / s.reached : 0.0);
}

}  

int main(int argc, char** argv) {
    const std::string modelPath = argc > 1 ? argv[1] : "model.txt";
    std::mt19937 rng(1234);
    ExpertController expert(kWheelbase);

    std::printf("Generating data from expert...\n");
    Dataset train = generateData(200000, expert, rng);
    Dataset val = generateData(20000, expert, rng);

    MLP net({features::kNumInputs, 32, 32, features::kNumOutputs});

    const int epochs = 30;
    const std::size_t batchSize = 64;
    std::vector<std::size_t> idx(train.X.size());
    for (std::size_t i = 0; i < idx.size(); ++i) idx[i] = i;

    std::printf("Training MLP %d-32-32-%d for %d epochs...\n",
                features::kNumInputs, features::kNumOutputs, epochs);
    for (int epoch = 1; epoch <= epochs; ++epoch) {
        const double lr = 3e-3 * std::pow(0.9, epoch - 1);
        std::shuffle(idx.begin(), idx.end(), rng);
        double trainLoss = 0.0;
        std::size_t batches = 0;
        for (std::size_t b = 0; b < idx.size(); b += batchSize) {
            trainLoss += net.trainBatch(train.X, train.Y, idx, b,
                                        std::min(b + batchSize, idx.size()), lr);
            ++batches;
        }
        if (epoch == 1 || epoch % 5 == 0) {
            std::printf("  epoch %2d  train MSE %.5f  val MSE %.5f\n", epoch,
                        trainLoss / batches, net.evaluate(val.X, val.Y));
        }
    }

    if (!net.save(modelPath)) {
        std::fprintf(stderr, "Failed to save model to %s\n", modelPath.c_str());
        return 1;
    }
    std::printf("Saved model to %s\n", modelPath.c_str());

    std::printf("\nClosed-loop evaluation (random start heading/speed, target 10-60 m away):\n");
    const int episodes = 200;
    NeuralController neural(net);
    printStats("expert", evaluateClosedLoop(expert, episodes, 99), episodes);
    printStats("neural", evaluateClosedLoop(neural, episodes, 99), episodes);
    return 0;
}
