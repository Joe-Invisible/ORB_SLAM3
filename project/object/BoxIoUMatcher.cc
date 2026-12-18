#include "project/object/BoxIoUMatcher.h"

#include <algorithm>

namespace project_object {

using project_filtering::Instance;

float BoxIoU(const cv::Rect& a, const cv::Rect& b) {
    if (a.area() <= 0 || b.area() <= 0) {
        return 0.0f;
    }

    const int intersection = (a & b).area();
    const int unionArea = a.area() + b.area() - intersection;

    return static_cast<float>(intersection) / static_cast<float>(unionArea);
}

namespace {

// Highest IoU first; ties broken by lower previous index, then lower
// current index.
bool ComesBefore(const BoxMatch& a, const BoxMatch& b) {
    if (a.iou != b.iou) {
        return a.iou > b.iou;
    }
    if (a.previous != b.previous) {
        return a.previous < b.previous;
    }
    return a.current < b.current;
}

}  // namespace

std::vector<BoxMatch> MatchBoxes(const std::vector<Instance>& previous,
                                 const std::vector<Instance>& current,
                                 const BoxMatchOptions& options) {
    // Score every allowed pair.
    std::vector<BoxMatch> candidates;

    for (std::size_t p = 0; p < previous.size(); ++p) {
        const Instance& before = previous[p];
        if (!before.isValid()) {
            continue;
        }

        for (std::size_t c = 0; c < current.size(); ++c) {
            const Instance& after = current[c];
            if (!after.isValid()) {
                continue;
            }
            if (options.requireSameClass && before.classId != after.classId) {
                continue;
            }

            const float iou = BoxIoU(before.box, after.box);
            if (iou <= 0.0f || iou < options.minIoU) {
                continue;
            }

            BoxMatch candidate;
            candidate.previous = static_cast<int>(p);
            candidate.current = static_cast<int>(c);
            candidate.iou = iou;
            candidates.push_back(candidate);
        }
    }

    std::sort(candidates.begin(), candidates.end(), ComesBefore);

    // Accept the best remaining pair whose two sides are both still free.
    std::vector<bool> previousUsed(previous.size(), false);
    std::vector<bool> currentUsed(current.size(), false);
    std::vector<BoxMatch> matches;

    for (const BoxMatch& candidate : candidates) {
        if (previousUsed[candidate.previous] || currentUsed[candidate.current]) {
            continue;
        }

        previousUsed[candidate.previous] = true;
        currentUsed[candidate.current] = true;
        matches.push_back(candidate);
    }

    return matches;
}

BoxIoUMatcher::BoxIoUMatcher(const BoxMatchOptions& options) :
    options_(options) {}

std::vector<TrackMatch> BoxIoUMatcher::match(const ObjectTrackList& tracks,
                                             const ObjectFrameObservation& frame,
                                             const ObjectMeasurementList& measurements) {
    (void)measurements;

    // trackBoxes[i] is the last instance of tracks[i], so BoxMatch::previous
    // is a track index.
    std::vector<Instance> trackBoxes;
    trackBoxes.reserve(tracks.size());
    for (const ObjectTrack& track : tracks) {
        trackBoxes.push_back(track.last.instance);
    }

    const std::vector<BoxMatch> boxMatches =
        MatchBoxes(trackBoxes, frame.segmentation.instances, options_);

    std::vector<TrackMatch> matches;
    matches.reserve(boxMatches.size());
    for (const BoxMatch& boxMatch : boxMatches) {
        TrackMatch match;
        match.track = boxMatch.previous;
        match.instance = boxMatch.current;
        match.score = boxMatch.iou;
        matches.push_back(match);
    }

    return matches;
}

}  // namespace project_object
