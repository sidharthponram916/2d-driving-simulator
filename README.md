# AutoEval

A 2D vehicle simulator in C++ with a neural-network driver that learns to steer a car to a target point.

![Neural driver vs. expert on 9 test scenarios](docs/simulation.png)

The car is simulated with the kinematic bicycle model. A small neural network takes the car's position, heading, speed and a target point, and outputs steering and acceleration. The network is trained by **imitation learning**: it learns to copy a hand-written "expert" driver.

Everything is plain C++20 with no external libraries, including the neural network.

## Quick start

Requires CMake 3.16+ and a C++20 compiler.

```bash
# Build
cmake -S . -B build
cmake --build build
cd build

# Train the neural network (~15 s), saves model.txt
./train

# Drive to a target with the trained network
./autoeval            # default target (40, 25)
./autoeval -30 -10    # any target x y

# Generate an animated visualization of 9 test drives
./visualize
open simulation.svg   # open in a web browser
```

Run `./train`, `./autoeval` and `./visualize` from the same folder; they read and write `model.txt` in the current directory.

## How it works

### 1. Vehicle physics: kinematic bicycle model

The car is modeled as a bicycle: one front wheel that steers and one rear wheel, `L` meters apart (the wheelbase, 2.5 m). Each timestep updates the state with:

```
x'       = v · cos(θ)
y'       = v · sin(θ)
θ'       = (v / L) · tan(δ)
v'       = a
```

where `θ` is heading, `v` is speed, `δ` is steering angle and `a` is acceleration. Commands are clamped to ±30° steering and −5…+3 m/s² acceleration. See [src/Vehicle.cpp](src/Vehicle.cpp).

### 2. The expert driver

[ExpertController](src/ExpertController.cpp) is a hand-written controller that the network learns from:

- **Steering:** pure-pursuit geometry. It drives a smooth arc toward the target, and turns at full lock when the target is to the side or behind.
- **Speed:** accelerates toward 15 m/s, slows when approaching the target so it could stop with gentle braking, and slows when not pointed at the target.

### 3. The neural network

[NeuralNet.cpp](src/NeuralNet.cpp) is a small multilayer perceptron written from scratch:

```
4 inputs → 32 (tanh) → 32 (tanh) → 2 outputs
```

| Inputs (relative to the car) | Outputs |
|---|---|
| distance to target (squashed to 0–1) | steering |
| sin and cos of the angle to the target | acceleration |
| speed | |

Using car-relative inputs means the network doesn't care where on the map the car is, only where the target is compared to the car.

**Driving** only uses forward propagation: multiply by the weights, add, apply `tanh`, layer by layer.

**Training** ([src/train.cpp](src/train.cpp)):

1. Generate 200,000 random driving situations (any distance, direction and speed).
2. Record what the expert does in each one.
3. Train the network to match it: mean-squared-error loss, backpropagation, Adam optimizer, 30 epochs.
4. Test both drivers in closed loop on 200 random scenarios.

Typical result:

```
expert   reached 200/200 (100.0%), avg time 5.97 s
neural   reached 200/200 (100.0%), avg time 5.99 s
```

## Programs

| Program | What it does |
|---|---|
| `train` | Trains the network and saves `model.txt`; prints loss and closed-loop results |
| `autoeval` | Drives to a target, prints the state every second, writes `trajectory.csv` |
| `visualize` | Runs 9 test scenarios and writes an animated `simulation.svg` with live speed and acceleration readouts |
| `test_vehicle` | Tests the physics (straight line, circle radius, turning direction) |
| `test_ml` | Tests the network (learns a simple function, save/load) and the expert |

Run all tests with `ctest` from the `build` folder.

## Project layout

```
include/            headers
src/
  Vehicle.cpp           bicycle-model physics
  Simulation.cpp        drive loop: run a controller until it reaches the target
  ExpertController.cpp  hand-written teacher driver
  NeuralNet.cpp         MLP: forward pass, backprop, Adam, save/load
  NeuralController.cpp  wraps the MLP as a driver (input/output conversion)
  train.cpp             training program
  main.cpp              demo program (autoeval)
  visualize.cpp         SVG visualization
tests/              unit tests
```

## Limitations

- **The network can only be as good as its teacher.** It copies the expert driver; it doesn't discover better driving.
- **No map or obstacles yet.** The car drives toward a single point in open space. A planned next step is a grid map with A* path planning, feeding waypoints to the network one at a time.
- **Forward driving only.** Targets behind the car are reached by looping around, not reversing.
- **Trained for one wheelbase (2.5 m).** Retrain after changing the vehicle.
# 2d-driving-simulator
# 2d-driving-simulator
