#pragma once

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

namespace project_filtering {

enum class SemanticObservation : signed char { Unobserved, Background, Masked };
enum class PointClassification { Unknown, Static, Dynamic };

// One vote per source keyframe. The asymmetric likelihood ratios give
// background pixels less weight than membership in the configured mask.
class SemanticBelief {
public:
    bool observe(unsigned long keyframe, SemanticObservation observation) {
        if (observation == SemanticObservation::Unobserved ||
            std::any_of(observations_.begin(), observations_.end(),
                        [keyframe](const auto& entry) { return entry.first == keyframe; })) {
            return false;
        }
        observations_.emplace_back(keyframe, observation);
        if (observation == SemanticObservation::Masked) {
            ++masked_;
        }
        return true;
    }

    bool empty() const { return observations_.empty(); }

    void merge(const SemanticBelief& other) {
        for (const auto& entry : other.observations_) {
            observe(entry.first, entry.second);
        }
    }

    double motionProbability() const {
        const auto background = observations_.size() - masked_;
        const double logOdds = masked_ * std::log(4.0) - background * std::log(1.5);
        return 1.0 / (1.0 + std::exp(-logOdds));
    }

    PointClassification classification() const {
        if (observations_.size() < 2) {
            return PointClassification::Unknown;
        }
        const double probability = motionProbability();
        if (masked_ >= 2 && probability >= 0.8) {
            return PointClassification::Dynamic;
        }
        return probability <= 0.35 ? PointClassification::Static : PointClassification::Unknown;
    }

private:
    std::vector<std::pair<unsigned long, SemanticObservation>> observations_;
    std::size_t masked_ = 0;
};

}  // namespace project_filtering
