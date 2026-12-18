#include "project/object/GaussianMatcher.h"
#include "project/object/BoxIoUMatcher.h"
#include "project/object/ObjectState.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace project_object {

using project_filtering::Instance;

double ChiSquare3Survival(double x) {
    if (x <= 0.0) {
        return 1.0;
    }
    const double pi = 3.14159265358979323846;
    return std::erfc(std::sqrt(x / 2.0)) + std::sqrt(2.0 * x / pi) * std::exp(-x / 2.0);
}

namespace {

// Hungarian algorithm for a rows x columns matrix with rows <= columns and
// only finite costs. Every row is assigned. Returns the column of each row.
//
// This is the shortest-augmenting-path formulation with row potentials u and
// column potentials v. Indices are 1-based inside; column 0 is a virtual
// column that holds the row being inserted.
std::vector<int> AssignAllRows(const std::vector<std::vector<double>>& cost) {
    const int rows = static_cast<int>(cost.size());
    const int columns = rows > 0 ? static_cast<int>(cost[0].size()) : 0;
    const double infinity = std::numeric_limits<double>::infinity();

    std::vector<double> u(rows + 1, 0.0);
    std::vector<double> v(columns + 1, 0.0);
    std::vector<int> rowOfColumn(columns + 1, 0);   // 0 = free column
    std::vector<int> previousColumn(columns + 1, 0);

    for (int row = 1; row <= rows; ++row) {
        rowOfColumn[0] = row;
        int column = 0;
        std::vector<double> slack(columns + 1, infinity);
        std::vector<bool> visited(columns + 1, false);

        // Grow a tree of tight edges until it reaches a free column.
        do {
            visited[column] = true;
            const int treeRow = rowOfColumn[column];
            double delta = infinity;
            int nextColumn = 0;

            for (int candidate = 1; candidate <= columns; ++candidate) {
                if (visited[candidate]) {
                    continue;
                }

                const double reduced =
                    cost[treeRow - 1][candidate - 1] - u[treeRow] - v[candidate];
                if (reduced < slack[candidate]) {
                    slack[candidate] = reduced;
                    previousColumn[candidate] = column;
                }
                if (slack[candidate] < delta) {
                    delta = slack[candidate];
                    nextColumn = candidate;
                }
            }

            for (int other = 0; other <= columns; ++other) {
                if (visited[other]) {
                    u[rowOfColumn[other]] += delta;
                    v[other] -= delta;
                } else {
                    slack[other] -= delta;
                }
            }
            column = nextColumn;
        } while (rowOfColumn[column] != 0);

        // Flip the augmenting path back to the virtual column.
        do {
            const int previous = previousColumn[column];
            rowOfColumn[column] = rowOfColumn[previous];
            column = previous;
        } while (column != 0);
    }

    std::vector<int> columnOfRow(rows, -1);
    for (int column = 1; column <= columns; ++column) {
        if (rowOfColumn[column] != 0) {
            columnOfRow[rowOfColumn[column] - 1] = column - 1;
        }
    }
    return columnOfRow;
}

}  // namespace

std::vector<int> SolveAssignment(const std::vector<std::vector<double>>& cost) {
    const std::size_t rows = cost.size();
    if (rows == 0) {
        return {};
    }
    const std::size_t columns = cost[0].size();
    for (const std::vector<double>& row : cost) {
        if (row.size() != columns) {
            throw std::invalid_argument("SolveAssignment: rows differ in length");
        }
    }
    if (columns == 0) {
        return std::vector<int>(rows, -1);
    }

    // A forbidden pair costs more than all allowed pairs together, so the
    // optimum uses as few of them as possible; they are dropped afterwards.
    double allowedTotal = 0.0;
    for (const std::vector<double>& row : cost) {
        for (double value : row) {
            if (value != ForbiddenCost) {
                allowedTotal += std::abs(value);
            }
        }
    }
    const double forbidden = allowedTotal + 1.0;

    // The solver needs rows <= columns; otherwise solve the transpose.
    const bool transpose = rows > columns;
    const std::size_t solverRows = transpose ? columns : rows;
    const std::size_t solverColumns = transpose ? rows : columns;

    std::vector<std::vector<double>> finite(solverRows, std::vector<double>(solverColumns));
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < columns; ++c) {
            const double value = cost[r][c] == ForbiddenCost ? forbidden : cost[r][c];
            if (transpose) {
                finite[c][r] = value;
            } else {
                finite[r][c] = value;
            }
        }
    }

    const std::vector<int> solved = AssignAllRows(finite);

    std::vector<int> columnOfRow(rows, -1);
    for (std::size_t i = 0; i < solved.size(); ++i) {
        const int r = transpose ? solved[i] : static_cast<int>(i);
        const int c = transpose ? static_cast<int>(i) : solved[i];
        if (r >= 0 && c >= 0 && cost[r][c] != ForbiddenCost) {
            columnOfRow[r] = c;
        }
    }
    return columnOfRow;
}

GaussianMatcher::GaussianMatcher(const GaussianMatchOptions& options) :
    options_(options) {}

std::string GaussianMatcher::name() const {
    return options_.useColour ? "gaussian+colour" : "gaussian";
}

std::vector<TrackMatch> GaussianMatcher::match(const ObjectTrackList& tracks,
                                               const ObjectFrameObservation& frame,
                                               const ObjectMeasurementList& measurements) {
    const std::vector<Instance>& instances = frame.segmentation.instances;
    const bool haveMeasurements = measurements.size() == instances.size();

    auto classesAgree = [this](const ObjectTrack& track, const Instance& instance) {
        return !options_.requireSameClass || track.classId == instance.classId;
    };
    auto measured = [&](std::size_t label) {
        return haveMeasurements && measurements[label].valid;
    };

    // Colour distance of a pair, or -1 when colour is not used for it.
    auto colourDistance = [&](const ObjectTrack& track, std::size_t label) {
        if (!options_.useColour || !haveMeasurements) {
            return -1.0;
        }
        const ColourHistogram& colour = measurements[label].colour;
        if (colour.empty() || track.appearance.size() != colour.size()) {
            return -1.0;
        }
        return BhattacharyyaDistance(track.appearance, colour);
    };
    auto colourVetoes = [&](double distance) {
        return distance > options_.maxColourDistance;
    };

    std::vector<bool> trackUsed(tracks.size(), false);
    std::vector<bool> instanceUsed(instances.size(), false);
    std::vector<TrackMatch> matches;

    // Stage 1: Mahalanobis gate and minimum total NIS.
    std::vector<std::vector<double>> cost(tracks.size(),
                                          std::vector<double>(instances.size(), ForbiddenCost));
    for (std::size_t t = 0; t < tracks.size(); ++t) {
        if (!tracks[t].prediction.available) {
            continue;
        }

        for (std::size_t label = 1; label < instances.size(); ++label) {
            if (!instances[label].isValid() || !measured(label) ||
                !classesAgree(tracks[t], instances[label])) {
                continue;
            }

            const double nis = ComputeInnovation(tracks[t].prediction, measurements[label]).nis;
            if (nis > options_.gateChiSquare) {
                continue;
            }

            const double distance = colourDistance(tracks[t], label);
            if (distance < 0.0) {
                cost[t][label] = nis;
            } else if (!colourVetoes(distance)) {
                const double colourTerm = distance / options_.colourSigma;
                cost[t][label] = nis + colourTerm * colourTerm;
            }
        }
    }

    const std::vector<int> assigned = SolveAssignment(cost);
    for (std::size_t t = 0; t < assigned.size(); ++t) {
        if (assigned[t] < 0) {
            continue;
        }

        TrackMatch match;
        match.track = static_cast<int>(t);
        match.instance = assigned[t];
        const double nis =
            ComputeInnovation(tracks[t].prediction, measurements[assigned[t]]).nis;
        match.score = static_cast<float>(ChiSquare3Survival(nis));
        matches.push_back(match);

        trackUsed[t] = true;
        instanceUsed[assigned[t]] = true;
    }

    // Stage 2: box IoU for pairs stage 1 could not compare.
    std::vector<BoxMatch> candidates;
    for (std::size_t t = 0; t < tracks.size(); ++t) {
        if (trackUsed[t]) {
            continue;
        }

        for (std::size_t label = 1; label < instances.size(); ++label) {
            if (instanceUsed[label] || !instances[label].isValid() ||
                !classesAgree(tracks[t], instances[label])) {
                continue;
            }

            const bool comparable = tracks[t].prediction.available && measured(label);
            if (comparable) {
                continue;
            }

            const float iou = BoxIoU(tracks[t].last.instance.box, instances[label].box);
            if (iou <= 0.0f || iou < options_.fallbackMinIoU) {
                continue;
            }
            if (colourVetoes(colourDistance(tracks[t], label))) {
                continue;
            }

            BoxMatch candidate;
            candidate.previous = static_cast<int>(t);
            candidate.current = static_cast<int>(label);
            candidate.iou = iou;
            candidates.push_back(candidate);
        }
    }

    // Highest IoU first; ties by lower track index, then lower label.
    std::sort(candidates.begin(), candidates.end(), [](const BoxMatch& a, const BoxMatch& b) {
        if (a.iou != b.iou) {
            return a.iou > b.iou;
        }
        if (a.previous != b.previous) {
            return a.previous < b.previous;
        }
        return a.current < b.current;
    });

    for (const BoxMatch& candidate : candidates) {
        if (trackUsed[candidate.previous] || instanceUsed[candidate.current]) {
            continue;
        }

        TrackMatch match;
        match.track = candidate.previous;
        match.instance = candidate.current;
        match.score = candidate.iou;
        matches.push_back(match);

        trackUsed[candidate.previous] = true;
        instanceUsed[candidate.current] = true;
    }

    return matches;
}

}  // namespace project_object
