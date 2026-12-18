#ifndef OBJECT_TRACK_H_
#define OBJECT_TRACK_H_

#include "project/filtering/InstanceSegmentation.h"
#include "project/object/ObjectFrameObservation.h"
#include "project/object/ObjectMeasurement.h"
#include "project/object/ObjectState.h"

#include <opencv2/core.hpp>
#include <Eigen/Core>
#include <Eigen/StdVector>
#include "sophus/se3.hpp"

#include <vector>

namespace project_object {

// One segmented instance of one frame, with everything an object matcher or
// a later motion estimate may need to compare it against another frame.
//
// Frame-level fields (pose, timestamp) are copied from the
// ObjectFrameObservation, so the record stays valid after that observation
// is gone.
struct ObjectInstanceObservation {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    unsigned long frame = 0;
    double timestamp = 0.0;

    // Instance label in that frame's segmentation.
    int label = project_filtering::InstanceSegmentation::BackgroundLabel;

    // Class, score and box (original input-image pixels).
    project_filtering::Instance instance;

    // Pixels of instance.box that carry this label: CV_8UC1, 255 inside the
    // instance and 0 elsewhere. Same size as the box.
    cv::Mat mask;

    // The whole input image of that frame, in the same coordinates as
    // instance.box. Shared with the frame observation, not copied: tracks
    // last matched in the same frame share one buffer, and a track keeps
    // that buffer alive until its next match or deletion. Read-only.
    cv::Mat image;

    // Camera pose of that frame; Tcw is valid only when hasPose is true.
    // Tcw is expressed in the coordinates of SLAM map `map`. Poses, and
    // feature world positions, from different maps are not comparable.
    bool hasPose = false;
    Sophus::SE3f Tcw;
    unsigned long map = 0;

    // Frame features whose instance label is this instance, in frame
    // keypoint order. Keypoints are in tracked-image coordinates, which may
    // be scaled from the box and mask coordinates.
    std::vector<ObjectFeature> features;

    // 3D measurement of this instance; invalid when the track manager has
    // no measurement source or the instance could not be measured.
    ObjectMeasurement measurement;
};

// Builds the record for one instance label of a segmented frame.
// label must index a valid instance of frame.segmentation.
ObjectInstanceObservation ObserveInstance(const ObjectFrameObservation& frame, int label);

struct ObjectTrack {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    int id = -1;

    // Class of the instance that created the track. A matcher that matches
    // across classes can change last.instance.classId but not this.
    int classId = project_filtering::Instance::BackgroundClassId;

    // Frame in which the track was created.
    unsigned long firstFrame = 0;

    // Number of updates in which the track was matched, including the
    // update that created it.
    int hits = 0;

    // Consecutive updates without a match. 0 right after a match.
    int misses = 0;

    // Existence probability r in [0, 1]. Stays 1 when the track manager
    // runs without a state model, where misses decide deletion instead.
    double existence = 1.0;

    // Geometric state, and its prediction into the latest segmented frame.
    // Only used when the track manager runs with a state model; state is
    // uninitialised until the track has a valid measurement in a frame with
    // a pose, and again after a change of SLAM map.
    ObjectState state;
    ObjectPrediction prediction;

    // Colour appearance model: the colour histograms of the matched
    // instances, blended over time. Empty unless the track manager uses
    // colour appearance, or before the first instance with a histogram.
    ColourHistogram appearance;

    // The most recent instance matched to this track. last.frame is the
    // frame of the last match.
    ObjectInstanceObservation last;
};

// Sophus::SE3f holds fixed-size vectorizable Eigen members, so containers
// of tracks need Eigen's aligned allocator under C++14.
using ObjectTrackList = std::vector<ObjectTrack, Eigen::aligned_allocator<ObjectTrack>>;

}  // namespace project_object

#endif  /* OBJECT_TRACK_H_ */
