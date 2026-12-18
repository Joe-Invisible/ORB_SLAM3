#ifndef OBJECT_MATCHER_H_
#define OBJECT_MATCHER_H_

#include "project/object/ObjectFrameObservation.h"
#include "project/object/ObjectMeasurement.h"
#include "project/object/ObjectTrack.h"

#include <string>
#include <vector>

namespace project_object {

// One proposed correspondence between a live track and an instance of the
// current frame.
struct TrackMatch {
    // Index into the tracks passed to ObjectMatcher::match.
    int track = -1;

    // Instance label in the current frame's segmentation.
    int instance = -1;

    // Matcher-defined association score; higher means more similar. Reported
    // in TrackAssignment for logging only; the track manager does not
    // interpret it.
    float score = 0.0f;
};

// Decides which instances of a new frame continue which existing tracks.
//
// The track manager owns track identity and lifetime; a matcher only
// proposes correspondences. Implementations may use anything in the frame
// observation (image, boxes, masks, features, map points, pose) and anything
// in the tracks' last observations, which keep their frame's image too.
// With a state model, each track's prediction into the current frame and
// each instance's 3D measurement are available as well.
//
// Contract for match():
//   - Each track index and each instance label appears at most once.
//   - Every instance label refers to a valid instance of frame.segmentation
//     (label >= 1, Instance::isValid()).
//   - Tracks and instances left out of the result are unmatched.
// The track manager checks this contract and throws std::logic_error when a
// matcher breaks it.
//
// State
//   match() may update internal state, such as a per-track motion model.
//   Key such state by ObjectTrack::id: track indices change between calls.
//   A track ID missing from the tracks passed to match() has been deleted
//   and will not appear again.
class ObjectMatcher {
public:
    virtual ~ObjectMatcher() = default;

    // Short identifier for logs, e.g. "box_iou".
    virtual std::string name() const = 0;

    // tracks are the live tracks, all last matched before frame.frame.
    // frame.segmentation.available() is true.
    //
    // measurements holds one entry per instance label when the track manager
    // has a measurement source, and is empty otherwise.
    virtual std::vector<TrackMatch> match(const ObjectTrackList& tracks,
                                          const ObjectFrameObservation& frame,
                                          const ObjectMeasurementList& measurements) = 0;
};

}  // namespace project_object

#endif  /* OBJECT_MATCHER_H_ */
