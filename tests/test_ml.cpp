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
#include <vector>

static int failures = 0;

static void check(bool cond, const char* msg) {
    std::printf("[%s] %s\n", cond ? "PASS" : "FAIL", msg);
    if (!cond) ++failures;
}

int main() {
    // 1. Backprop sanity check: the MLP can learn y = sin(3x) on [-1, 1].
    {
        std::mt19937 rng(7);
        std::uniform_real_distribution<double> u(-1.0, 1.0);
        std::vector<std::vector<double>> X, Y;
        for (int i = 0; i < 2000; ++i) {
            double x = u(rng);
            X.push_back({x});
            Y.push_back({std::sin(3 * x)});
        }
        std::vector<std::size_t> idx(X.size());
        for (std::size_t i = 0; i < idx.size(); ++i) idx[i] = i;

        MLP net({1, 16, 1});
        const double before = net.evaluate(X, Y);
        for (int epoch = 0; epoch < 200; ++epoch)
            for (std::size_t b = 0; b < idx.size(); b += 32)
                net.trainBatch(X, Y, idx, b, std::min(b + 32, idx.size()), 1e-2);
        const double after = net.evaluate(X, Y);
        std::printf("  sin fit MSE: %.5f -> %.5f\n", before, after);
        check(after < 5e-3 && after < before / 100, "MLP learns a simple nonlinear function");

        // 2. Save/load round trip gives identical outputs.
        net.save("test_model.tmp");
        MLP loaded;
        check(loaded.load("test_model.tmp") &&
                  loaded.forward({0.3})[0] == net.forward({0.3})[0],
              "save/load round trip");
        std::remove("test_model.tmp");
    }

    // 3. Control encode/decode are inverses.
    {
        Control c{0.2, -2.5};
        Control back = features::decodeControl(features::encodeControl(c));
        check(std::abs(back.steering - c.steering) < 1e-12 &&
                  std::abs(back.accel - c.accel) < 1e-12,
              "control encode/decode round trip");
    }

    // 4. The expert itself reaches targets in every direction.
    {
        ExpertController expert(2.5);
        int reached = 0;
        for (int k = 0; k < 8; ++k) {
            const double b = k * std::numbers::pi / 4;
            Vehicle car(0, 0, 0, 0, 0, 0, 2.5);
            if (runEpisode(car, expert, 30 * std::cos(b), 30 * std::sin(b)).reached) ++reached;
        }
        std::printf("  expert reached %d/8 targets\n", reached);
        check(reached == 8, "expert reaches targets in all directions (incl. behind)");
    }

    std::printf(failures == 0 ? "\nAll tests passed.\n" : "\n%d test(s) failed.\n", failures);
    return failures == 0 ? 0 : 1;
}
