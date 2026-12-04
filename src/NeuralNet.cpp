#include "NeuralNet.h"

#include <cmath>
#include <fstream>
#include <random>

MLP::MLP(const std::vector<int>& sizes, std::uint32_t seed) {
    std::mt19937 rng(seed);
    for (std::size_t l = 0; l + 1 < sizes.size(); ++l) {
        Layer layer;
        layer.in = sizes[l];
        layer.out = sizes[l + 1];

        std::normal_distribution<double> dist(0.0, std::sqrt(1.0 / layer.in));
        layer.W.resize(static_cast<std::size_t>(layer.in) * layer.out);
        for (double& w : layer.W) w = dist(rng);
        layer.b.assign(layer.out, 0.0);
        layers_.push_back(std::move(layer));
    }
    allocateOptimizerState();
}

void MLP::allocateOptimizerState() {
    for (Layer& L : layers_) {
        L.gW.assign(L.W.size(), 0.0);
        L.mW.assign(L.W.size(), 0.0);
        L.vW.assign(L.W.size(), 0.0);
        L.gb.assign(L.b.size(), 0.0);
        L.mb.assign(L.b.size(), 0.0);
        L.vb.assign(L.b.size(), 0.0);
    }
    adamStep_ = 0;
}

int MLP::inputSize() const { return layers_.empty() ? 0 : layers_.front().in; }
int MLP::outputSize() const { return layers_.empty() ? 0 : layers_.back().out; }

std::vector<double> MLP::forward(const std::vector<double>& input) const {
    std::vector<double> a = input;
    for (std::size_t l = 0; l < layers_.size(); ++l) {
        const Layer& L = layers_[l];
        const bool isOutput = (l + 1 == layers_.size());
        std::vector<double> z(L.out);
        for (int o = 0; o < L.out; ++o) {
            double sum = L.b[o];
            for (int i = 0; i < L.in; ++i) sum += L.W[o * L.in + i] * a[i];
            z[o] = isOutput ? sum : std::tanh(sum);
        }
        a = std::move(z);
    }
    return a;
}

double MLP::trainBatch(const std::vector<std::vector<double>>& X,
                       const std::vector<std::vector<double>>& Y,
                       const std::vector<std::size_t>& idx,
                       std::size_t begin, std::size_t end, double learningRate) {
    for (Layer& L : layers_) {
        std::fill(L.gW.begin(), L.gW.end(), 0.0);
        std::fill(L.gb.begin(), L.gb.end(), 0.0);
    }

    const std::size_t batchSize = end - begin;
    double totalLoss = 0.0;

    // activations[l] = input to layer l (activations[0] is the network input)
    std::vector<std::vector<double>> activations(layers_.size() + 1);

    for (std::size_t s = begin; s < end; ++s) {
        const auto& x = X[idx[s]];
        const auto& y = Y[idx[s]];

        // ---- forward pass, remembering every layer's output ----
        activations[0] = x;
        for (std::size_t l = 0; l < layers_.size(); ++l) {
            const Layer& L = layers_[l];
            const bool isOutput = (l + 1 == layers_.size());
            auto& out = activations[l + 1];
            out.assign(L.out, 0.0);
            for (int o = 0; o < L.out; ++o) {
                double sum = L.b[o];
                for (int i = 0; i < L.in; ++i) sum += L.W[o * L.in + i] * activations[l][i];
                out[o] = isOutput ? sum : std::tanh(sum);
            }
        }

        const auto& pred = activations.back();
        std::vector<double> delta(pred.size());
        for (std::size_t k = 0; k < pred.size(); ++k) {
            const double err = pred[k] - y[k];
            totalLoss += err * err / pred.size();
            delta[k] = 2.0 * err / pred.size();
        }

        for (std::size_t l = layers_.size(); l-- > 0;) {
            Layer& L = layers_[l];
            const auto& in = activations[l];
            for (int o = 0; o < L.out; ++o) {
                L.gb[o] += delta[o];
                for (int i = 0; i < L.in; ++i) L.gW[o * L.in + i] += delta[o] * in[i];
            }
            if (l == 0) break;
            std::vector<double> prevDelta(L.in, 0.0);
            for (int i = 0; i < L.in; ++i) {
                double sum = 0.0;
                for (int o = 0; o < L.out; ++o) sum += L.W[o * L.in + i] * delta[o];
                prevDelta[i] = sum * (1.0 - in[i] * in[i]);
            }
            delta = std::move(prevDelta);
        }
    }

    constexpr double beta1 = 0.9, beta2 = 0.999, eps = 1e-8;
    ++adamStep_;
    const double corr1 = 1.0 - std::pow(beta1, adamStep_);
    const double corr2 = 1.0 - std::pow(beta2, adamStep_);
    auto adam = [&](std::vector<double>& p, const std::vector<double>& g,
                    std::vector<double>& m, std::vector<double>& v) {
        for (std::size_t k = 0; k < p.size(); ++k) {
            const double grad = g[k] / batchSize;
            m[k] = beta1 * m[k] + (1 - beta1) * grad;
            v[k] = beta2 * v[k] + (1 - beta2) * grad * grad;
            p[k] -= learningRate * (m[k] / corr1) / (std::sqrt(v[k] / corr2) + eps);
        }
    };
    for (Layer& L : layers_) {
        adam(L.W, L.gW, L.mW, L.vW);
        adam(L.b, L.gb, L.mb, L.vb);
    }

    return totalLoss / batchSize;
}

double MLP::evaluate(const std::vector<std::vector<double>>& X,
                     const std::vector<std::vector<double>>& Y) const {
    double total = 0.0;
    for (std::size_t s = 0; s < X.size(); ++s) {
        const auto pred = forward(X[s]);
        for (std::size_t k = 0; k < pred.size(); ++k) {
            const double err = pred[k] - Y[s][k];
            total += err * err / pred.size();
        }
    }
    return X.empty() ? 0.0 : total / X.size();
}

bool MLP::save(const std::string& path) const {
    std::ofstream f(path);
    if (!f) return false;
    f.precision(17);
    f << "MLP " << layers_.size() << "\n";
    for (const Layer& L : layers_) {
        f << L.in << " " << L.out << "\n";
        for (double w : L.W) f << w << " ";
        f << "\n";
        for (double b : L.b) f << b << " ";
        f << "\n";
    }
    return static_cast<bool>(f);
}

bool MLP::load(const std::string& path) {
    std::ifstream f(path);
    std::string magic;
    std::size_t numLayers = 0;
    if (!(f >> magic >> numLayers) || magic != "MLP") return false;

    std::vector<Layer> layers(numLayers);
    for (Layer& L : layers) {
        if (!(f >> L.in >> L.out)) return false;
        L.W.resize(static_cast<std::size_t>(L.in) * L.out);
        L.b.resize(L.out);
        for (double& w : L.W) if (!(f >> w)) return false;
        for (double& b : L.b) if (!(f >> b)) return false;
    }
    layers_ = std::move(layers);
    allocateOptimizerState();
    return true;
}
