// Runs a set of driving scenarios and renders them as an animated SVG
// (open the output file in any web browser).
//
// Usage: ./visualize [model_path] [output_svg]
//   defaults: model.txt, simulation.svg

#include "ExpertController.h"
#include "NeuralController.h"
#include "NeuralNet.h"
#include "Simulation.h"
#include "Vehicle.h"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <numbers>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr double kWheelbase = 2.5;

struct Sample {
    double t, x, y, speed, accel;
};

struct Run {
    std::vector<Sample> path;
    EpisodeResult result;
};

Run simulate(Controller& controller, double tx, double ty) {
    Run run;
    Vehicle car(0, 0, 0, 0, 0, 0, kWheelbase);  // origin, stopped, facing east
    run.path.push_back({0, 0, 0, 0, 0});
    run.result = runEpisode(car, controller, tx, ty, {}, [&](const Vehicle& v, double t) {
        run.path.push_back({t, v.x(), v.y(), v.speed(), v.accel()});
    });
    // The first command is only known after step 1; show it at t = 0 too.
    if (run.path.size() > 1) run.path[0].accel = run.path[1].accel;
    return run;
}

// ---- layout ----
constexpr int kCols = 3;
constexpr double kPlot = 280;       // plot area size (px)
constexpr double kHeader = 66;      // title area above each plot
constexpr double kGap = 24;
constexpr double kTop = 92;         // page title + legend
constexpr double kWorld = 48;       // plot shows [-kWorld, kWorld] meters in x and y
constexpr double kScale = kPlot / (2 * kWorld);

struct Panel {
    double ox, oy;  // top-left of the plot area
    double sx(double x) const { return ox + (x + kWorld) * kScale; }
    double sy(double y) const { return oy + (kWorld - y) * kScale; }  // y up
};

std::string pathData(const Panel& p, const std::vector<Sample>& s) {
    std::ostringstream d;
    d.precision(5);
    for (std::size_t i = 0; i < s.size(); ++i)
        d << (i == 0 ? "M" : "L") << p.sx(s[i].x) << "," << p.sy(s[i].y) << " ";
    return d.str();
}

// Colors are written out (no CSS variables) so every SVG viewer renders them.
const char* kStyle = R"(
  <style>
    text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; }
    .bg { fill: #fcfcfb; }
    .title { font-size: 20px; font-weight: 600; fill: #0b0b0b; }
    .sub { font-size: 13px; fill: #52514e; }
    .ptitle { font-size: 14px; font-weight: 600; fill: #0b0b0b; }
    .pmeta { font-size: 12px; fill: #52514e; }
    .live { font-size: 12px; font-weight: 600; fill: #0b0b0b; font-variant-numeric: tabular-nums; }
    .live-dot { fill: #2a78d6; }
    .axis { font-size: 10px; fill: #8a8984; }
    .frame { fill: none; stroke: #d4d3cd; stroke-width: 1; }
    .grid { stroke: #e6e5e0; stroke-width: 1; }
    .expert { fill: none; stroke: #eb6834; stroke-width: 2; stroke-dasharray: 5 4;
              stroke-linecap: round; stroke-linejoin: round; }
    .neural { fill: none; stroke: #2a78d6; stroke-width: 2;
              stroke-linecap: round; stroke-linejoin: round; }
    .hit { fill: none; stroke: #000; stroke-opacity: 0; stroke-width: 12; }
    .tol { fill: none; stroke: #52514e; stroke-width: 1; stroke-dasharray: 2 2; }
    .target { fill: #0b0b0b; }
    .start { fill: #fcfcfb; stroke: #0b0b0b; stroke-width: 2; }
    .car { fill: #2a78d6; stroke: #fcfcfb; stroke-width: 2; }
    .sw-n { stroke: #2a78d6; stroke-width: 2; }
    .sw-e { stroke: #eb6834; stroke-width: 2; stroke-dasharray: 5 4; }
    @media (prefers-color-scheme: dark) {
      .bg, .start { fill: #1a1a19; }
      .title, .ptitle, .target, .live { fill: #f0efec; }
      .live-dot { fill: #3987e5; }
      .sub, .pmeta { fill: #c3c2b7; }
      .axis { fill: #8f8e87; }
      .frame { stroke: #3a3a37; }
      .grid { stroke: #2c2c2a; }
      .tol { stroke: #c3c2b7; }
      .start { stroke: #f0efec; }
      .expert, .sw-e { stroke: #d95926; }
      .neural, .sw-n { stroke: #3987e5; }
      .car { fill: #3987e5; stroke: #1a1a19; }
    }
  </style>
)";

}  // namespace

int main(int argc, char** argv) {
    const std::string modelPath = argc > 1 ? argv[1] : "model.txt";
    const std::string outPath = argc > 2 ? argv[2] : "simulation.svg";

    MLP net;
    if (!net.load(modelPath)) {
        std::fprintf(stderr, "Could not load %s. Run ./train first.\n", modelPath.c_str());
        return 1;
    }
    NeuralController neural(net);
    ExpertController expert(kWheelbase);

    // 8 targets 30 m away in every direction (car always starts facing east),
    // plus the default demo target.
    struct Scenario { std::string name; double tx, ty; };
    std::vector<Scenario> scenarios;
    const char* dirNames[] = {"Ahead", "Ahead-left", "Left", "Behind-left",
                              "Behind", "Behind-right", "Right", "Ahead-right"};
    for (int k = 0; k < 8; ++k) {
        const double b = k * std::numbers::pi / 4;
        scenarios.push_back({dirNames[k], std::round(30 * std::cos(b) * 10) / 10 + 0.0,
                             std::round(30 * std::sin(b) * 10) / 10 + 0.0});
    }
    scenarios.push_back({"Demo target", 40, 25});

    const int rows = static_cast<int>((scenarios.size() + kCols - 1) / kCols);
    const double width = kGap + kCols * (kPlot + kGap);
    const double height = kTop + rows * (kHeader + kPlot + kGap) + 8;

    std::ostringstream svg;
    svg.precision(5);
    svg << "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"" << width << "\" height=\""
        << height << "\" viewBox=\"0 0 " << width << " " << height << "\">\n"
        << kStyle << "<rect class=\"bg\" width=\"100%\" height=\"100%\"/>\n";

    // Page title + legend
    svg << "<text class=\"title\" x=\"" << kGap << "\" y=\"34\">Neural driver vs. expert: "
        << "closed-loop test runs</text>\n"
        << "<text class=\"sub\" x=\"" << kGap << "\" y=\"56\">Car starts at the open circle, "
        << "stopped, facing east (right). Animation plays in real time. Hover a path for details.</text>\n";
    const double ly = 78;
    svg << "<line class=\"sw-n\" x1=\"" << kGap << "\" y1=\"" << ly << "\" x2=\"" << kGap + 24
        << "\" y2=\"" << ly << "\"/><text class=\"sub\" x=\"" << kGap + 30 << "\" y=\"" << ly + 4
        << "\">Neural network</text>\n"
        << "<line class=\"sw-e\" x1=\"" << kGap + 150 << "\" y1=\"" << ly << "\" x2=\""
        << kGap + 174 << "\" y2=\"" << ly << "\"/><text class=\"sub\" x=\"" << kGap + 180
        << "\" y=\"" << ly + 4 << "\">Expert (teacher)</text>\n"
        << "<circle class=\"target\" cx=\"" << kGap + 306 << "\" cy=\"" << ly << "\" r=\"4\"/>"
        << "<text class=\"sub\" x=\"" << kGap + 316 << "\" y=\"" << ly + 4
        << "\">Target (dashed ring = 1.5 m goal tolerance)</text>\n";

    int neuralReached = 0, expertReached = 0;
    std::ostringstream liveData;  // per-panel time series for the live readout script
    liveData.precision(4);

    for (std::size_t i = 0; i < scenarios.size(); ++i) {
        const auto& sc = scenarios[i];
        const Run n = simulate(neural, sc.tx, sc.ty);
        const Run e = simulate(expert, sc.tx, sc.ty);
        neuralReached += n.result.reached;
        expertReached += e.result.reached;

        const int col = static_cast<int>(i % kCols), row = static_cast<int>(i / kCols);
        const double px = kGap + col * (kPlot + kGap);
        const double py = kTop + row * (kHeader + kPlot + kGap);
        const Panel p{px, py + kHeader};

        // Panel header: status as text + symbol (never color alone)
        char meta[160];
        std::snprintf(meta, sizeof meta, "Neural: %s %.1f s  ·  Expert: %s %.1f s",
                      n.result.reached ? "✓" : "✗", n.result.time,
                      e.result.reached ? "✓" : "✗", e.result.time);
        svg << "<g>\n<text class=\"ptitle\" x=\"" << px << "\" y=\"" << py + 18 << "\">"
            << sc.name << " (" << sc.tx << ", " << sc.ty << ")</text>\n"
            << "<text class=\"pmeta\" x=\"" << px << "\" y=\"" << py + 36 << "\">" << meta
            << "</text>\n"
            // Live readout for the animated (neural) car; updated by the script below.
            << "<circle class=\"live-dot\" cx=\"" << px + 4 << "\" cy=\"" << py + 52
            << "\" r=\"4\"/><text class=\"live\" id=\"live-" << i << "\" x=\"" << px + 14
            << "\" y=\"" << py + 56 << "\">t 0.0 s · Speed 0.0 m/s · Accel +0.0 m/s²</text>\n";

        // Grid every 10 m, frame, axis labels
        for (int g = -40; g <= 40; g += 10) {
            svg << "<line class=\"grid\" x1=\"" << p.sx(g) << "\" y1=\"" << p.sy(-kWorld)
                << "\" x2=\"" << p.sx(g) << "\" y2=\"" << p.sy(kWorld) << "\"/>"
                << "<line class=\"grid\" x1=\"" << p.sx(-kWorld) << "\" y1=\"" << p.sy(g)
                << "\" x2=\"" << p.sx(kWorld) << "\" y2=\"" << p.sy(g) << "\"/>\n";
        }
        svg << "<rect class=\"frame\" x=\"" << p.ox << "\" y=\"" << p.oy << "\" width=\""
            << kPlot << "\" height=\"" << kPlot << "\"/>\n";
        if (i == 0) {
            svg << "<text class=\"axis\" x=\"" << p.sx(kWorld) - 4 << "\" y=\"" << p.sy(0) - 4
                << "\" text-anchor=\"end\">x (m)</text>"
                << "<text class=\"axis\" x=\"" << p.sx(0) + 4 << "\" y=\"" << p.sy(kWorld) + 12
                << "\">y (m)</text>"
                << "<text class=\"axis\" x=\"" << p.sx(20) << "\" y=\"" << p.sy(-kWorld) - 4
                << "\" text-anchor=\"middle\">20</text>"
                << "<text class=\"axis\" x=\"" << p.sx(-20) << "\" y=\"" << p.sy(-kWorld) - 4
                << "\" text-anchor=\"middle\">-20</text>\n";
        }

        // Target with goal-tolerance ring
        svg << "<circle class=\"tol\" cx=\"" << p.sx(sc.tx) << "\" cy=\"" << p.sy(sc.ty)
            << "\" r=\"" << 1.5 * kScale << "\"/><circle class=\"target\" cx=\""
            << p.sx(sc.tx) << "\" cy=\"" << p.sy(sc.ty) << "\" r=\"4\"/>\n";

        // Paths (neural drawn last, on top). Wide invisible copy = bigger hover target.
        const std::string nd = pathData(p, n.path), ed = pathData(p, e.path);
        char tip[200];
        std::snprintf(tip, sizeof tip, "Expert — %s in %.2f s, final distance %.2f m",
                      e.result.reached ? "reached" : "missed", e.result.time,
                      e.result.finalDistance);
        svg << "<g><title>" << tip << "</title><path class=\"hit\" d=\"" << ed
            << "\"/><path class=\"expert\" d=\"" << ed << "\"/></g>\n";
        double topSpeed = 0;
        for (const auto& s : n.path) topSpeed = std::max(topSpeed, s.speed);
        std::snprintf(tip, sizeof tip,
                      "Neural network — %s in %.2f s, top speed %.1f m/s, final distance %.2f m",
                      n.result.reached ? "reached" : "missed", n.result.time, topSpeed,
                      n.result.finalDistance);
        svg << "<g><title>" << tip << "</title><path class=\"hit\" d=\"" << nd
            << "\"/><path class=\"neural\" d=\"" << nd << "\"/></g>\n";

        // Start marker
        svg << "<circle class=\"start\" cx=\"" << p.sx(0) << "\" cy=\"" << p.sy(0)
            << "\" r=\"5\"/>\n";

        // Animated car following the neural path at its real speed:
        // keyPoints = fraction of path length covered at each keyTime.
        std::vector<double> cum{0.0};
        for (std::size_t k = 1; k < n.path.size(); ++k)
            cum.push_back(cum.back() + std::hypot(n.path[k].x - n.path[k - 1].x,
                                                  n.path[k].y - n.path[k - 1].y));
        const double total = cum.back(), dur = n.path.back().t;
        if (total > 0 && dur > 0) {
            std::ostringstream kt, kp;
            kt.precision(4);
            kp.precision(4);
            // Total loop = drive time + 1 s parked at the target before restarting.
            const double loop = dur + 1.0;
            const std::size_t stride = 4, last = n.path.size() - 1;
            for (std::size_t k = 0; k < last; k += stride) {
                kt << n.path[k].t / loop << ";";
                kp << cum[k] / total << ";";
            }
            kt << dur / loop << ";1";
            kp << "1;1";
            svg << "<polygon class=\"car\" points=\"8,0 -6,-5 -6,5\">"
                << "<animateMotion dur=\"" << loop << "s\" repeatCount=\"indefinite\" "
                << "rotate=\"auto\" calcMode=\"linear\" path=\"" << nd << "\" keyTimes=\""
                << kt.str() << "\" keyPoints=\"" << kp.str() << "\" fill=\"freeze\"/>"
                << "</polygon>\n";

            // Speed/accel every 0.1 s for the live readout (same clock as the animation).
            liveData << "{loop:" << loop << ",dur:" << dur << ",t:[";
            for (std::size_t k = 0; k <= last; k += 2) liveData << n.path[k].t << ",";
            liveData << "],v:[";
            for (std::size_t k = 0; k <= last; k += 2) liveData << n.path[k].speed << ",";
            liveData << "],a:[";
            for (std::size_t k = 0; k <= last; k += 2) liveData << n.path[k].accel << ",";
            liveData << "]},\n";
        } else {
            liveData << "null,\n";
        }
        svg << "</g>\n";
    }

    // Live readout: reads the SVG animation clock so numbers stay in sync with the car.
    svg << "<script><![CDATA[\nconst runs = [\n" << liveData.str() << "];\n" << R"JS(
const root = document.documentElement;
function sample(r, tt) {
  // last sample at or before tt (binary search)
  let lo = 0, hi = r.t.length - 1;
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (r.t[mid] <= tt) lo = mid; else hi = mid - 1; }
  return lo;
}
function tick() {
  const now = root.getCurrentTime ? root.getCurrentTime() : performance.now() / 1000;
  runs.forEach((r, i) => {
    const el = document.getElementById('live-' + i);
    if (!r || !el) return;
    const tt = now % r.loop;
    const arrived = tt >= r.dur;
    const k = arrived ? r.t.length - 1 : sample(r, tt);
    const a = r.a[k];
    el.textContent = 't ' + Math.min(tt, r.dur).toFixed(1) + ' s · Speed ' + r.v[k].toFixed(1) +
      ' m/s · Accel ' + (a < 0 ? '−' : '+') + Math.abs(a).toFixed(1) + ' m/s²' +
      (arrived ? ' · arrived' : '');
  });
  requestAnimationFrame(tick);
}
requestAnimationFrame(tick);
)JS" << "]]></script>\n";
    svg << "</svg>\n";
    std::ofstream(outPath) << svg.str();
    std::printf("Neural reached %d/%zu targets, expert reached %d/%zu.\n", neuralReached,
                scenarios.size(), expertReached, scenarios.size());
    std::printf("Wrote %s (open it in a web browser)\n", outPath.c_str());
    return 0;
}
