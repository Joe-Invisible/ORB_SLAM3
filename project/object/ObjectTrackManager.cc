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

    const std::vector<TrackMatch> matches = matcher_->match(tracks_, frame);
    checkMatches(matches, frame);

    const std::vector<Instance>& instances = frame.segmentation.instances;
    std::vector<TrackAssignment> assignments(instances.size());
    std::vector<bool> trackMatched(tracks_.size(), false);

    // Continue matched tracks with the new instance.
    for (const TrackMatch& match : matches) {
        ObjectTrack& track = tracks_[match.track];

        track.last = ObserveInstance(frame, match.instance);
        track.hits += 1;
        track.misses = 0;
        trackMatched[match.track] = true;

        assignments[match.instance].track = track.id;
        assignments[match.instance].score = match.score;
    }

    // Count a miss for every track that found no instance in this frame.
    for (std::size_t i = 0; i < tracks_.size(); ++i) {
        if (!trackMatched[i]) {
            tracks_[i].misses += 1;
        }
    }
    deleteMissedTracks();

    // Every valid instance left without a track starts a new one.
    for (std::size_t label = 1; label < instances.size(); ++label) {
        const bool alreadyAssigned = assignments[label].track >= 0;
        if (!instances[label].isValid() || alreadyAssigned) {
            continue;
        }

        assignments[label].track = createTrack(frame, static_cast<int>(label));
        assignments[label].created = true;
    }

    return assignments;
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

int ObjectTrackManager::createTrack(const ObjectFrameObservation& frame, int label) {
    ObjectTrack track;
    track.id = nextId_;
    track.classId = frame.segmentation.instances[label].classId;
    track.firstFrame = frame.frame;
    track.hits = 1;
    track.misses = 0;
    track.last = ObserveInstance(frame, label);

    nextId_ += 1;

    // New IDs are always the largest, so appending keeps tracks_ ordered by ID.
    tracks_.push_back(track);
    return track.id;
}

}  // namespace project_object
