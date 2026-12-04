#include "Simulation.h"

#include <cmath>

Observation observe(const Vehicle& car, double targetX, double targetY) {
    return {car.x(), car.y(), car.heading(), car.speed(), targetX, targetY};
}

EpisodeResult runEpisode(Vehicle& car, Controller& controller,
                         double targetX, double targetY,
                         const EpisodeConfig& cfg,
                         const std::function<void(const Vehicle&, double)>& onStep) {
    EpisodeResult result;
    double t = 0.0;
    while (true) {
        const double dist = std::hypot(targetX - car.x(), targetY - car.y());
        result.finalDistance = dist;
        result.time = t;
        if (dist <= cfg.goalTolerance) {
            result.reached = true;
            return result;
        }
        if (t >= cfg.maxTime) return result;

        const Control c = controller.act(observe(car, targetX, targetY));
        car.setControls(c.steering, c.accel);
        car.update(cfg.dt);
        t += cfg.dt;
        if (onStep) onStep(car, t);
    }
}
