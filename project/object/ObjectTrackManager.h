#ifndef OBJECT_TRACK_MANAGER_H_
#define OBJECT_TRACK_MANAGER_H_

#include "project/object/ObjectFrameObservation.h"
#include "project/object/ObjectMatcher.h"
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
 * Each update:
 *   1. deletes tracks whose last match is too many frames old;
 *   2. asks the matcher for track-instance correspondences;
 *   3. continues each matched track with its instance, and counts a miss for
 *      every unmatched track, deleting tracks that missed too often;
 *   4. starts a new track for every unmatched instance.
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
    // without a match.
    int maxMisses = 2;

    // A track is deleted when more than this many frames have passed since
    // its last match.
    unsigned long maxFrameGap = 10;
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
};

class ObjectTrackManager {
public:
    // Throws std::invalid_argument when matcher is null.
    explicit ObjectTrackManager(std::unique_ptr<ObjectMatcher> matcher,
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

    // Deletes all tracks and forgets the previous frame number, so the next
    // update may start from any frame, e.g. after ORB-SLAM3 resets its frame
    // IDs. Track IDs keep increasing from where they were.
    void reset();

private:
    void deleteStaleTracks(unsigned long frame);
    void deleteMissedTracks();
    void checkMatches(const std::vector<TrackMatch>& matches,
                      const ObjectFrameObservation& frame) const;
    int createTrack(const ObjectFrameObservation& frame, int label);

    std::unique_ptr<ObjectMatcher> matcher_;
    ObjectTrackOptions options_;
    ObjectTrackList tracks_;
    int nextId_ = 1;

    bool haveUpdate_ = false;
    unsigned long lastUpdateFrame_ = 0;
};

}  // namespace project_object

#endif  /* OBJECT_TRACK_MANAGER_H_ */
