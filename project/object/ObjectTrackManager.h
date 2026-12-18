#ifndef OBJECT_TRACK_MANAGER_H_
#define OBJECT_TRACK_MANAGER_H_

#include "project/object/ObjectFrameObservation.h"
#include "project/object/ObjectMatcher.h"
#include "project/object/ObjectMeasurement.h"
#include "project/object/ObjectState.h"
#include "project/object/ObjectTrack.h"

#include <memory>
#include <vector>

/*
 * Object tracks built from per-frame instance segmentation.
 *
 * The manager owns track identity and lifetime. Deciding which instance
 * continues which track is delegated to an ObjectMatcher, so the
 * association method can change without touching the track bookkeeping.
 *
 * Two modes:
 *
 *   Image space (no state model). Each update:
 *     1. deletes tracks whose last match is too many frames old;
 *     2. asks the matcher for track-instance correspondences;
 *     3. continues each matched track with its instance, and counts a miss
 *        for every unmatched track, deleting tracks that missed too often;
 *     4. starts a new track for every unmatched instance.
 *
 *   With a state model (docs/OBJECT_REPRESENTATION.md, section 5). Each
 *   update:
 *     1. deletes tracks whose last match is too many frames old;
 *     2. measures every instance with the measurement source;
 *     3. predicts every track into the frame: state, visibility and
 *        detection probability P_D. A track whose state belongs to another
 *        SLAM map is re-initialised from its next measurement;
 *     4. asks the matcher for correspondences, which may use the
 *        predictions and measurements;
 *     5. updates each matched track's state with its measurement (or
 *        initialises it) and raises its existence probability r;
 *     6. lowers r of every unmatched track according to its P_D, so a miss
 *        while occluded or out of view costs nothing;
 *     7. deletes tracks with r below minExistence, or whose position has
 *        become too uncertain to re-identify;
 *     8. starts a new track for every unmatched instance with a valid
 *        measurement and a detection score of at least birthMinScore.
 *        Other unmatched instances get no track.
 *
 *   With useColour, step 2 also computes each instance's colour histogram,
 *   and steps 5 and 8 blend it into the track's appearance model, which the
 *   matcher can then compare. Without it, no histogram is computed.
 *
 * Existence update
 *   A miss uses the Bernoulli filter's missed-detection update,
 *       r <- r (1 - P_D) / (1 - r P_D).
 *   A match uses the detection update with a constant likelihood ratio L of
 *   "object" against "clutter" for the matched measurement,
 *       r <- r L / (1 - r + r L),
 *   which is a first-version simplification of a measurement-dependent
 *   ratio. A new track starts with r equal to its detection score. r is
 *   capped at maxExistence.
 *
 * Frame gaps
 *   Updates arrive only for frames that were segmented, so frame numbers can
 *   skip. Two limits therefore apply:
 *     - misses counts updates in which the track was not matched, i.e.
 *       segmentation ran and did not find the object;
 *     - the frame gap counts frames since the track was last matched,
 *       including frames that were never segmented.
 *   A track whose frame gap already exceeds maxFrameGap is deleted before
 *   matching, so matchers never compare against a stale observation.
 *
 * Track IDs start at 1, increase by one per new track, and are never reused
 * within one manager, even after reset(). Frame numbers alone are not unique
 * across a reset, but track IDs are.
 *
 * Not thread-safe: the owner calls update() from one thread.
 */

namespace project_object {

struct ObjectTrackOptions {
    // A track is deleted after more than this many consecutive updates
    // without a match. Not used with a state model.
    int maxMisses = 2;

    // A track is deleted when more than this many frames have passed since
    // its last match.
    unsigned long maxFrameGap = 10;
};

// Track lifetime and state options of a manager with a state model.
struct StateTrackingOptions {
    GaussianStateOptions state;

    // Unmatched instances start a track only with at least this detection
    // score.
    float birthMinScore = 0.5f;

    // Likelihood ratio L of the existence update for a matched track.
    double matchLikelihoodRatio = 10.0;

    // Tracks are deleted when r falls below this.
    double minExistence = 0.1;

    // r is capped at this value. At r = 1 a miss could never lower r again,
    // and repeated matches reach 1 in floating point.
    double maxExistence = 0.999;

    // Tracks are deleted when the largest standard deviation of their
    // position exceeds this, in metres.
    double maxPositionSigma = 1.0;

    // Colour appearance: compute instance histograms and keep a model per
    // track. Off for the geometric-only tracker.
    bool useColour = false;
    ColourHistogramOptions colour;

    // Weight of a new histogram in a track's appearance model.
    float colourModelRate = 0.1f;
};

// Outcome of one update for one instance of the segmentation.
struct TrackAssignment {
    // ID of the track this instance belongs to; -1 for the background
    // placeholder.
    int track = -1;

    // Matcher score of the match that continued the track. 0 when the
    // instance started a new track.
    float score = 0.0f;

    // The instance started a new track in this update.
    bool created = false;

    // With a state model: the track's state was updated with this
    // instance's measurement, with this normalised innovation squared
    // (-1 when it was not, e.g. a new track or an invalid measurement).
    bool stateUpdated = false;
    double nis = -1.0;

    // With colour appearance: Bhattacharyya distance of this instance's
    // histogram to the track's appearance model before the update; -1 when
    // either is missing or the instance started a new track.
    double colourDistance = -1.0;
};

class ObjectTrackManager {
public:
    // Image-space tracking. Throws std::invalid_argument when matcher is null.
    explicit ObjectTrackManager(std::unique_ptr<ObjectMatcher> matcher,
                                const ObjectTrackOptions& options = ObjectTrackOptions());

    // Tracking with a Gaussian state model fed by measurements. Throws
    // std::invalid_argument when matcher or measurements is null.
    ObjectTrackManager(std::unique_ptr<ObjectMatcher> matcher,
                       std::unique_ptr<ObjectMeasurementSource> measurements,
                       const StateTrackingOptions& stateOptions,
                       const ObjectTrackOptions& options = ObjectTrackOptions());

    // Associates the instances of one segmented frame with the current tracks.
    //
    // Frames must be passed in strictly increasing frame.frame order;
    // otherwise std::invalid_argument is thrown. A matcher that breaks the
    // ObjectMatcher contract causes std::logic_error before any match is
    // applied: no track is continued, created or charged a miss for this
    // frame. Stale tracks (step 1) have already been deleted by then.
    //
    // Returns one assignment per entry of frame.segmentation.instances, so
    // the result is indexed by instance label; index 0 is the background
    // placeholder and has track -1.
    //
    // When frame.segmentation.available() is false the frame was not
    // segmented, which says nothing about whether objects are present. The
    // tracks are then left unchanged and an empty vector is returned.
    std::vector<TrackAssignment> update(const ObjectFrameObservation& frame);

    // Tracks alive after the latest update, ordered by ID.
    const ObjectTrackList& tracks() const { return tracks_; }

    const ObjectMatcher& matcher() const { return *matcher_; }

    // True when the manager runs with a state model.
    bool hasStateModel() const { return measurements_ != nullptr; }

    // Deletes all tracks and forgets the previous frame number, so the next
    // update may start from any frame, e.g. after ORB-SLAM3 resets its frame
    // IDs. Track IDs keep increasing from where they were.
    void reset();

private:
    void deleteStaleTracks(unsigned long frame);
    void deleteMissedTracks();
    void deleteUnlikelyTracks();
    void predictTracks(const ObjectFrameObservation& frame);
    void checkMatches(const std::vector<TrackMatch>& matches,
                      const ObjectFrameObservation& frame) const;
    void continueTrack(ObjectTrack& track, const ObjectFrameObservation& frame, int label,
                       const ObjectMeasurementList& measurements,
                       TrackAssignment& assignment) const;
    void measureColours(const ObjectFrameObservation& frame,
                        ObjectMeasurementList& measurements) const;
    void missTrack(ObjectTrack& track) const;
    bool mayCreateTrack(const ObjectFrameObservation& frame, int label,
                        const ObjectMeasurementList& measurements) const;
    int createTrack(const ObjectFrameObservation& frame, int label,
                    const ObjectMeasurementList& measurements);

    std::unique_ptr<ObjectMatcher> matcher_;
    ObjectTrackOptions options_;

    // Null in image-space mode.
    std::unique_ptr<ObjectMeasurementSource> measurements_;
    StateTrackingOptions stateOptions_;
    GaussianStateModel stateModel_;

    ObjectTrackList tracks_;
    int nextId_ = 1;

    bool haveUpdate_ = false;
    unsigned long lastUpdateFrame_ = 0;
};

}  // namespace project_object

#endif  /* OBJECT_TRACK_MANAGER_H_ */
