#ifndef GAUSSIAN_MATCHER_H_
#define GAUSSIAN_MATCHER_H_

#include "project/object/ObjectMatcher.h"

#include <limits>
#include <string>
#include <vector>

/*
 * Association of instances with tracks by the Mahalanobis distance of each
 * instance's 3D measurement to each track's predicted centre.
 *
 * Needs a track manager with a state model, which predicts every track into
 * the frame before matching.
 *
 * Two stages:
 *   1. Tracks with an available prediction against instances with a valid
 *      measurement. A pair is allowed when the classes agree (optional) and
 *      its normalised innovation squared (NIS) is within gateChiSquare. The
 *      allowed pairs are assigned one-to-one (Hungarian algorithm) with the
 *      smallest total cost: the NIS, plus a colour term with useColour (see
 *      below). TrackMatch::score is the chi-square (3 degrees
 *      of freedom) probability of a NIS at least that large: 1 for a perfect
 *      prediction, falling towards 0 at the gate.
 *   2. Box IoU, as in BoxIoUMatcher, for what stage 1 cannot compare: a
 *      remaining track without a prediction (state not initialised yet, or
 *      reset by a map change) or a remaining instance without a valid
 *      measurement. Greedy by descending IoU of the track's last box;
 *      TrackMatch::score is the IoU. Pairs that stage 1 could compare but
 *      rejected at the gate are not reconsidered here.
 *
 * Colour appearance (useColour)
 *   When both the track's appearance model and the instance's histogram
 *   exist (the track manager computes them with useColour), their
 *   Bhattacharyya distance d (0 identical, 1 disjoint) is used in both
 *   stages:
 *     - a pair with d > maxColourDistance is never matched;
 *     - in stage 1 the cost of an allowed pair becomes
 *       NIS + (d / colourSigma)^2, so among geometrically plausible pairs the
 *       better colour match wins.
 *   The geometric gate still applies to the NIS alone. Without useColour,
 *   or when either histogram is missing, matching is purely geometric.
 */

namespace project_object {

struct GaussianMatchOptions {
    // Largest NIS of an allowed pair; the default is the 99% quantile of
    // chi-square with 3 degrees of freedom.
    double gateChiSquare = 11.34;

    // Only match instances whose class equals the track's class.
    bool requireSameClass = true;

    // Smallest box IoU accepted in stage 2.
    float fallbackMinIoU = 0.3f;

    // Colour appearance; see the comment at the top of this file.
    bool useColour = false;
    double maxColourDistance = 0.6;
    double colourSigma = 0.25;
};

// Probability that a chi-square variable with 3 degrees of freedom is at
// least x.
double ChiSquare3Survival(double x);

// Marks a pair that must not be assigned in SolveAssignment.
constexpr double ForbiddenCost = std::numeric_limits<double>::infinity();

// Minimum-cost one-to-one assignment of rows to columns (Hungarian
// algorithm). cost[r][c] is the cost of assigning row r to column c, or
// ForbiddenCost. All rows must have the same length. Returns, for each row,
// its column or -1 when it stays unassigned. Among the assignments with the
// most allowed pairs, the total cost is minimal.
std::vector<int> SolveAssignment(const std::vector<std::vector<double>>& cost);

class GaussianMatcher : public ObjectMatcher {
public:
    explicit GaussianMatcher(const GaussianMatchOptions& options = GaussianMatchOptions());

    // "gaussian", or "gaussian+colour" with colour appearance.
    std::string name() const override;

    std::vector<TrackMatch> match(const ObjectTrackList& tracks,
                                  const ObjectFrameObservation& frame,
                                  const ObjectMeasurementList& measurements) override;

    const GaussianMatchOptions& options() const { return options_; }

private:
    GaussianMatchOptions options_;
};

}  // namespace project_object

#endif  /* GAUSSIAN_MATCHER_H_ */
