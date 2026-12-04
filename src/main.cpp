#include "NeuralController.h"
#include "NeuralNet.h"
#include "Simulation.h"
#include "Vehicle.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>

int main(int argc, char** argv) {
    const double targetX = argc > 2 ? std::atof(argv[1]) : 40.0;
    const double targetY = argc > 2 ? std::atof(argv[2]) : 25.0;
    const std::string modelPath = argc > 3 ? argv[3] : "model.txt";

    MLP net;
    if (!net.load(modelPath)) {
        std::fprintf(stderr, "Could not load %s. Run ./train first.\n", modelPath.c_str());
        return 1;
    }
    NeuralController driver(net);

    Vehicle car(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.5);

    std::ofstream csv("trajectory.csv");
    csv << "t,x,y,heading,speed,steering,accel\n";

    std::printf("Driving to target (%.1f, %.1f)\n", targetX, targetY);
    int step = 0;
    const auto result = runEpisode(car, driver, targetX, targetY, {},
        [&](const Vehicle& v, double t) {
            csv << t << "," << v.x() << "," << v.y() << "," << v.heading() << ","
                << v.speed() << "," << v.steeringAngle() << "," << v.accel() << "\n";
            if (++step % 20 == 0) { 
                std::printf("t=%5.1fs  ", t);
                v.printState();
            }
        });

    if (result.reached) {
        std::printf("Reached target in %.2f s\n", result.time);
    } else {
        std::printf("Did not reach target (%.2f m away after %.1f s)\n",
                    result.finalDistance, result.time);
    }
    std::printf("Trajectory written to trajectory.csv\n");
    return result.reached ? 0 : 2;
}
