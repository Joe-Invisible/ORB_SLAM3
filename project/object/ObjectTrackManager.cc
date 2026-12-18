#include "project/object/ObjectTrackManager.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace project_object {

using project_filtering::Instance;

ObjectTrackManager::ObjectTrackManager(std::unique_ptr<ObjectMatcher> matcher,
                                       const ObjectTrackOptions& options) :
    matcher_(std::move(matcher)),
    options_(options) {
    if (!matcher_) {
        throw std::invalid_argument("ObjectTrackManager: matcher must not be null");
    }
}

ObjectTrackManager::ObjectTrackManager(std::unique_ptr<ObjectMatcher> matcher,
                                       std::unique_ptr<ObjectMeasurementSource> measurements,
                                       const StateTrackingOptions& stateOptions,
                                       const ObjectTrackOptions& options) :
    matcher_(std::move(matcher)),
    options_(options),
    measurements_(std::move(measurements)),
    stateOptions_(stateOptions),
    stateModel_(stateOptions.state) {
    if (!matcher_) {
        throw std::invalid_argument("ObjectTrackManager: matcher must not be null");
    }
    if (!measurements_) {
        throw std::invalid_argument("ObjectTrackManager: measurement source must not be null");
    }
}

std::vector<TrackAssignment> ObjectTrackManager::update(const ObjectFrameObservation& frame) {
    if (haveUpdate_ && frame.frame <= lastUpdateFrame_) {
        throw std::invalid_argument("ObjectTrackManager::update: frame " +
                                    std::to_string(frame.frame) +
                                    " is not after the previous frame " +
                                    std::to_string(lastUpdateFrame_));
    }
    haveUpdate_ = true;
    lastUpdateFrame_ = frame.frame;

    if (!frame.segmentation.available()) {
        return {};
    }

    deleteStaleTracks(frame.frame);

    ObjectMeasurementList measurements;
    if (hasStateModel()) {
        measurements = measurements_->measure(frame);
        if (stateOptions_.useColour) {
            measureColours(frame, measurements);
        }
        predictTracks(frame);
    }

    const std::vector<TrackMatch> matches = matcher_->match(tracks_, frame, measurements);
    checkMatches(matches, frame);

    const std::vector<Instance>& instances = frame.segmentation.instances;
    std::vector<TrackAssignment> assignments(instances.size());
    std::vector<bool> trackMatched(tracks_.size(), false);

    // Continue matched tracks with the new instance.
    for (const TrackMatch& match : matches) {
        ObjectTrack& track = tracks_[match.track];
        TrackAssignment& assignment = assignments[match.instance];

        continueTrack(track, frame, match.instance, measurements, assignment);
        trackMatched[match.track] = true;

        assignment.track = track.id;
        assignment.score = match.score;
    }

    // Charge a miss to every track that found no instance in this frame.
    for (std::size_t i = 0; i < tracks_.size(); ++i) {
        if (!trackMatched[i]) {
            missTrack(tracks_[i]);
        }
    }

    if (hasStateModel()) {
        deleteUnlikelyTracks();
    } else {
        deleteMissedTracks();
    }

    // Instances left without a track may start a new one.
    for (std::size_t label = 1; label < instances.size(); ++label) {
        const int instanceLabel = static_cast<int>(label);
        const bool alreadyAssigned = assignments[label].track >= 0;
        if (alreadyAssigned || !mayCreateTrack(frame, instanceLabel, measurements)) {
            continue;
        }

        assignments[label].track = createTrack(frame, instanceLabel, measurements);
        assignments[label].created = true;
    }

    return assignments;
}

void ObjectTrackManager::predictTracks(const ObjectFrameObservation& frame) {
    for (ObjectTrack& track : tracks_) {
        // Poses of different maps are not comparable: start the state again
        // from the track's next measurement, keeping its identity.
        if (track.state.initialised && track.state.map != frame.map) {
            track.state = ObjectState();
        }

        track.prediction = stateModel_.predict(track.state, frame);
    }
}

void ObjectTrackManager::measureColours(const ObjectFrameObservation& frame,
                                        ObjectMeasurementList& measurements) const {
    const std::vector<Instance>& instances = frame.segmentation.instances;
    for (std::size_t label = 1; label < instances.size(); ++label) {
        if (instances[label].isValid()) {
            measurements[label].colour =
                ComputeColourHistogram(frame, static_cast<int>(label), stateOptions_.colour);
        }
    }
}

void ObjectTrackManager::continueTrack(ObjectTrack& track, const ObjectFrameObservation& frame,
                                       int label, const ObjectMeasurementList& measurements,
                                       TrackAssignment& assignment) const {
    track.last = ObserveInstance(frame, label);
    track.hits += 1;
    track.misses = 0;

    if (!hasStateModel()) {
        return;
    }

    const ObjectMeasurement& measurement = measurements[label];
    track.last.measurement = measurement;

    if (measurement.valid && track.prediction.available) {
        const ObjectInnovation innovation =
            stateModel_.update(track.state, track.prediction, frame, measurement);
        assignment.stateUpdated = true;
        assignment.nis = innovation.nis;
    } else if (measurement.valid && !track.state.initialised && frame.hasPose) {
        stateModel_.initialise(track.state, frame, measurement);
    }

    const ColourHistogram& colour = measurement.colour;
    if (!colour.empty() && !track.appearance.empty()) {
        assignment.colourDistance = BhattacharyyaDistance(colour, track.appearance);
    }
    BlendHistogram(track.appearance, colour, stateOptions_.colourModelRate);

    const double r = track.existence;
    const double L = stateOptions_.matchLikelihoodRatio;
    track.existence = std::min(r * L / (1.0 - r + r * L), stateOptions_.maxExistence);
}

void ObjectTrackManager::missTrack(ObjectTrack& track) const {
    track.misses += 1;

    if (!hasStateModel()) {
        return;
    }

    // An unavailable prediction has P_D = 0, so r is unchanged.
    const double r = track.existence;
    const double detection = track.prediction.detectionProbability;
    track.existence = r * (1.0 - detection) / (1.0 - r * detection);
}

bool ObjectTrackManager::mayCreateTrack(const ObjectFrameObservation& frame, int label,
                                        const ObjectMeasurementList& measurements) const {
    const Instance& instance = frame.segmentation.instances[label];
    if (!instance.isValid()) {
        return false;
    }
    if (!hasStateModel()) {
        return true;
    }

    return instance.score >= stateOptions_.birthMinScore &&
           measurements[label].valid &&
           frame.hasPose;
}

void ObjectTrackManager::reset() {
    tracks_.clear();
    haveUpdate_ = false;
    lastUpdateFrame_ = 0;
}

void ObjectTrackManager::deleteStaleTracks(unsigned long frame) {
    const unsigned long maxFrameGap = options_.maxFrameGap;

    auto isStale = [frame, maxFrameGap](const ObjectTrack& track) {
        return frame - track.last.frame > maxFrameGap;
    };

    tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(), isStale), tracks_.end());
}

void ObjectTrackManager::deleteMissedTracks() {
    const int maxMisses = options_.maxMisses;

    auto missedTooOften = [maxMisses](const ObjectTrack& track) {
        return track.misses > maxMisses;
    };

    tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(), missedTooOften), tracks_.end());
}

// Matched tracks always survive: a match only raises r, and their position
// uncertainty has just been reduced (or the state was just initialised).
void ObjectTrackManager::deleteUnlikelyTracks() {
    const double minExistence = stateOptions_.minExistence;
    const double maxPositionSigma = stateOptions_.maxPositionSigma;

    auto unlikely = [minExistence, maxPositionSigma](const ObjectTrack& track) {
        if (track.misses == 0) {
            return false;
        }
        if (track.existence < minExistence) {
            return true;
        }
        return track.state.initialised && PositionSigma(track.state) > maxPositionSigma;
    };

    tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(), unlikely), tracks_.end());
}

// Runs before any track is modified, so a faulty matcher leaves the tracks
// as they were.
void ObjectTrackManager::checkMatches(const std::vector<TrackMatch>& matches,
                                      const ObjectFrameObservation& frame) const {
    const std::vector<Instance>& instances = frame.segmentation.instances;
    std::vector<bool> trackUsed(tracks_.size(), false);
    std::vector<bool> instanceUsed(instances.size(), false);

    for (const TrackMatch& match : matches) {
        const std::string where = "matcher '" + matcher_->name() + "' at frame " +
                                  std::to_string(frame.frame) + ": ";

        const bool trackInRange =
            match.track >= 0 && static_cast<std::size_t>(match.track) < tracks_.size();
        if (!trackInRange) {
            throw std::logic_error(where + "track index " + std::to_string(match.track) +
                                   " is out of range");
        }

        const bool instanceInRange =
            match.instance > 0 && static_cast<std::size_t>(match.instance) < instances.size();
        if (!instanceInRange || !instances[match.instance].isValid()) {
            throw std::logic_error(where + "instance label " + std::to_string(match.instance) +
                                   " is not a valid instance");
        }

        if (trackUsed[match.track] || instanceUsed[match.instance]) {
            throw std::logic_error(where + "track index " + std::to_string(match.track) +
                                   " or instance label " + std::to_string(match.instance) +
                                   " is matched more than once");
        }

        trackUsed[match.track] = true;
        instanceUsed[match.instance] = true;
    }
}

int ObjectTrackManager::createTrack(const ObjectFrameObservation& frame, int label,
                                    const ObjectMeasurementList& measurements) {
    const Instance& instance = frame.segmentation.instances[label];

    ObjectTrack track;
    track.id = nextId_;
    track.classId = instance.classId;
    track.firstFrame = frame.frame;
    track.hits = 1;
    track.misses = 0;
    track.last = ObserveInstance(frame, label);

    // mayCreateTrack() has checked the measurement and pose.
    if (hasStateModel()) {
        track.last.measurement = measurements[label];
        track.existence = std::min(static_cast<double>(instance.score),
                                   stateOptions_.maxExistence);
        stateModel_.initialise(track.state, frame, measurements[label]);
        track.appearance = measurements[label].colour;
    }

    nextId_ += 1;

    // New IDs are always the largest, so appending keeps tracks_ ordered by ID.
    tracks_.push_back(track);
    return track.id;
}

}  // namespace project_object
