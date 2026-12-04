#pragma once

#include <cstdint>
#include <string>
#include <vector>

class MLP {
public:
    MLP() = default;
    explicit MLP(const std::vector<int>& sizes, std::uint32_t seed = 42);

    std::vector<double> forward(const std::vector<double>& input) const;

    double trainBatch(const std::vector<std::vector<double>>& X,
                      const std::vector<std::vector<double>>& Y,
                      const std::vector<std::size_t>& idx,
                      std::size_t begin, std::size_t end, double learningRate);

    double evaluate(const std::vector<std::vector<double>>& X,
                    const std::vector<std::vector<double>>& Y) const;

    bool save(const std::string& path) const;
    bool load(const std::string& path);

    int inputSize() const;
    int outputSize() const;

private:
    struct Layer {
        int in = 0, out = 0;
        std::vector<double> W, b;    
        std::vector<double> gW, gb;  
        std::vector<double> mW, vW, mb, vb;  
    };

    void allocateOptimizerState();

    std::vector<Layer> layers_;
    long adamStep_ = 0;
};
