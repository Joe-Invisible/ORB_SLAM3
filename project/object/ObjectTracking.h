#ifndef OBJECT_TRACKING_H_
#define OBJECT_TRACKING_H_

#include "project/object/ObjectFrameObservation.h"
#include "project/object/ObjectTrackManager.h"

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

/*
 * Object tracking on its own thread, fed by SLAM tracking.
 *
 * consume() runs on the SLAM tracking thread with the map-update lock held.
 * It only moves the observation into a queue and returns; a worker thread
 * runs the ObjectTrackManager and writes the CSV logs.
 *
 * Overload
 *   Each queued observation holds a frame image, so the queue is bounded.
 *   When it is full, the oldest queued observation is dropped and logged as
 *   dropped_overload. The manager treats the resulting frame gap like any
 *   other unsegmented frame.
 *
 * Frame numbering
 *   ORB-SLAM3 restarts Frame::mnId from 0 after a full system reset. When a
 *   frame number is not after the previous one, the worker resets the
 *   manager and starts a new sequence. Track IDs stay unique across
 *   sequences; frame numbers are unique only within one.
 *
 *   A change of active SLAM map keeps the tracks, since they are image-space
 *   identities. Poses in their last observations then belong to the old map
 *   (see ObjectInstanceObservation::map).
 *
 * Preview
 *   With renderPreview, the worker draws each tracked frame for the viewer:
 *   every instance is filled and tagged with the colour and ID of its track,
 *   so a colour that stays on an object shows that matching kept its
 *   identity. With a state model, tracks that found no instance but are
 *   predicted inside the image are outlined at their predicted box and
 *   labelled with their visibility. latestPreview() returns the most recent
 *   drawing.
 *
 * Logs, written to the output directory:
 *   object_frames.csv  one row per observation received:
 *     sequence,frame,slam_timestamp_s,map,status,instances,matched,created,
 *     live_tracks,queue_ms,update_ms
 *     status is tracked, no_segmentation, dropped_overload or failed.
 *     Rows of dropped frames carry only sequence, frame, timestamp, map and
 *     status; the other columns are -1.
 *   object_tracks.csv  one row per segmented instance of a tracked frame:
 *     sequence,frame,slam_timestamp_s,track,label,class_id,detection_score,
 *     box_x,box_y,box_w,box_h,created,match_score,hits,features,map_points,
 *     measured,centre_x,centre_y,centre_z,depth_inliers,truncated_h,
 *     truncated_v,state_updated,nis,existence,colour_distance
 *     Box in original input-image pixels. hits is the track's hit count
 *     after this frame. features and map_points count the instance's
 *     keypoints and those with a tracked map point. An instance that
 *     started no track (state model: score or measurement too poor) has
 *     track -1 and hits 0.
 *     The remaining columns come from the state model: measured is 1 when
 *     the instance has a valid 3D measurement, whose centre (camera frame,
 *     metres) is left empty otherwise; truncated_h and truncated_v are 1
 *     when the instance is cut off at its left or right, or top or bottom
 *     (ObjectMeasurement); nis is -1 unless the track's state was updated
 *     with it. Without a state model, measured and
 *     state_updated are 0, nis is -1 and existence is 1. colour_distance
 *     is the Bhattacharyya distance of the instance to its track's colour
 *     model before the update, -1 without colour appearance or for a new
 *     track.
 *
 *   object_states.csv  with a state model only; one row per live track
 *     after each tracked frame, including tracks not matched in it:
 *     sequence,frame,slam_timestamp_s,track,class_id,label,created,hits,
 *     misses,existence,visibility,in_view,occluded,detection_probability,
 *     state_map,position_x,position_y,position_z,velocity_x,velocity_y,
 *     velocity_z,position_sigma,velocity_chi2,extent_1,extent_2,extent_3
 *     label is the matched instance, or -1. visibility and the three
 *     fractions describe the prediction into this frame, made before the
 *     update (unknown for a track created in it). Position and velocity are
 *     in the world frame of SLAM map state_map, after the update; they and
 *     the following columns are empty while the state is not initialised.
 *     velocity_chi2 tests "the object is static" (chi-square, 3 degrees of
 *     freedom); extent_* are standard deviations of the object's spread
 *     along its principal axes, largest first.
 */

namespace project_object {

struct ObjectTrackingOptions {
    // Most observations waiting for the worker. Must be at least 1.
    std::size_t maxQueuedFrames = 8;

    // Draw a preview of each tracked frame for the viewer. Costs a copy and
    // drawing of the frame image per observation; leave off without a viewer.
    bool renderPreview = false;
};

class ObjectTracking : public ObjectObservationSink {
public:
    struct Statistics {
        long received = 0;
        long tracked = 0;           // updated the tracks
        long noSegmentation = 0;    // segmentation result had no label image
        long dropped = 0;           // dropped because the queue was full
        long failed = 0;            // the manager threw; frame not applied
        long sequences = 0;         // frame-number sequences started
    };

    // Opens the CSV logs in outputDir and starts the worker thread.
    // Throws std::runtime_error if a log cannot be opened, and
    // std::invalid_argument if options.maxQueuedFrames is 0.
    ObjectTracking(ObjectTrackManager manager, const std::string& outputDir,
                   const ObjectTrackingOptions& options = ObjectTrackingOptions());

    // Calls stop().
    ~ObjectTracking() override;

    ObjectTracking(const ObjectTracking&) = delete;
    ObjectTracking& operator=(const ObjectTracking&) = delete;

    // Queues the observation and returns. Observations received after
    // stop() are ignored.
    void consume(ObjectFrameObservation&& observation) override;

    // Processes every observation already queued, then joins the worker and
    // flushes the logs. Safe to call more than once.
    void stop();

    Statistics statistics() const;

    // The latest tracked frame drawn with its track IDs, including a header
    // strip; empty before the first one or without renderPreview. Copies
    // share pixels with the published image, which is never modified.
    cv::Mat latestPreview() override;

private:
    using Clock = std::chrono::steady_clock;

    struct Job {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW

        ObjectFrameObservation observation;
        Clock::time_point queued;
    };

    // Identity of an observation dropped from the queue, kept until the
    // worker logs it.
    struct DroppedFrame {
        unsigned long frame = 0;
        double timestamp = 0.0;
        unsigned long map = 0;
    };

    void run();
    void process(const Job& job);
    void startSequenceIfRenumbered(unsigned long frame);

    void writeFrameRow(const ObjectFrameObservation& observation, const char* status,
                       const std::vector<TrackAssignment>& assignments,
                       double queueMs, double updateMs);
    void writeDroppedRow(const DroppedFrame& dropped);
    void writeTrackRows(const ObjectFrameObservation& observation,
                        const std::vector<TrackAssignment>& assignments);
    void writeStateRows(const ObjectFrameObservation& observation,
                        const std::vector<TrackAssignment>& assignments);
    void renderPreview(const ObjectFrameObservation& observation,
                       const std::vector<TrackAssignment>& assignments);
    void drawUnmatchedPredictions(cv::Mat& image,
                                  const std::vector<TrackAssignment>& assignments) const;

    const ObjectTrack* findTrack(int id) const;

    // Used only by the worker thread, apart from construction.
    ObjectTrackManager manager_;
    std::ofstream framesLog_;
    std::ofstream tracksLog_;
    std::ofstream statesLog_;   // open only with a state model
    bool haveFrame_ = false;
    unsigned long lastFrame_ = 0;
    long sequence_ = 0;

    const ObjectTrackingOptions options_;

    // Shared between consume(), stop() and the worker; guarded by mutex_.
    mutable std::mutex mutex_;
    std::condition_variable wake_;
    std::deque<std::unique_ptr<Job>> queue_;
    std::vector<DroppedFrame> dropped_;
    Statistics statistics_;
    cv::Mat latestPreview_;
    bool stopping_ = false;

    // Serializes stop() calls.
    std::mutex stopMutex_;
    std::thread worker_;
};

}  // namespace project_object

#endif  /* OBJECT_TRACKING_H_ */
