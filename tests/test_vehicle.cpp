#include "Vehicle.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numbers>

static int failures = 0;

static void check(bool cond, const char* msg) {
    std::printf("[%s] %s\n", cond ? "PASS" : "FAIL", msg);
    if (!cond) ++failures;
}

int main() {
    const double pi = std::numbers::pi;
    const double v = 10.0;
    const double L = 2.5;
    const double delta = 10.0 * pi / 180.0;
    const double dt = 0.001;

    // 1. Zero steering -> straight line, heading unchanged.
    {
        Vehicle car(0, 0, v, 0, 0, 0.0, L);
        for (int i = 0; i < 1000; ++i) car.update(dt);
        check(std::abs(car.y()) < 1e-9 && std::abs(car.heading()) < 1e-12,
              "zero steering drives straight");
    }

    // 2. Constant steering -> circle of radius R = L / tan(delta),
    //    centered at (0, R) when starting at origin heading east.
    {
        const double R = L / std::tan(delta);
        const double period = 2.0 * pi * R / v;
        const int steps = static_cast<int>(period / dt);

        Vehicle car(0, 0, v, 0, 0, delta, L);
        double maxRadiusErr = 0.0;
        for (int i = 0; i < steps; ++i) {
            car.update(dt);
            double r = std::hypot(car.x() - 0.0, car.y() - R);
            maxRadiusErr = std::max(maxRadiusErr, std::abs(r - R));
        }
        std::printf("  R = %.3f m, max radius error = %.4f m\n", R, maxRadiusErr);
        check(maxRadiusErr < 0.01 * R, "constant steering stays on expected circle");

        double distToStart = std::hypot(car.x(), car.y());
        std::printf("  distance from start after one period = %.4f m\n", distToStart);
        check(distToStart < 0.05, "returns to start after one full loop");
    }

    // 3. Heading rate matches v/L * tan(delta) over a short interval.
    {
        Vehicle car(0, 0, v, 0, 0, delta, L);
        const double T = 0.5;
        for (int i = 0; i < static_cast<int>(T / dt); ++i) car.update(dt);
        double expected = v / L * std::tan(delta) * T;
        check(std::abs(car.heading() - expected) < 1e-6, "heading rate = v/L * tan(delta)");
    }

    // 4. Negative steering turns right (y goes negative).
    {
        Vehicle car(0, 0, v, 0, 0, -delta, L);
        for (int i = 0; i < 500; ++i) car.update(dt);
        check(car.y() < 0 && car.heading() < 0, "negative steering turns right");
    }

    std::printf(failures == 0 ? "\nAll tests passed.\n" : "\n%d test(s) failed.\n", failures);
    return failures == 0 ? 0 : 1;
}
