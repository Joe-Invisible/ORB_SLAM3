#ifndef OBJECT_FRAME_OBSERVATION_H_
#define OBJECT_FRAME_OBSERVATION_H_

#include "project/filtering/InstanceSegmentation.h"
#include "project/filtering/SemanticBelief.h"

#include <opencv2/core.hpp>
#include <Eigen/Core>
#include "sophus/se3.hpp"

#include <vector>

/*
 * Per-frame input to object tracking: one tracked frame joined with its
 * asynchronous segmentation result.
 *
 * Timing
 *   A frame is submitted for segmentation before it is tracked, so inference
 *   runs in parallel with tracking of that frame. The joined observation is
 *   delivered while a later frame is tracked (deliveredFrame). When inference
 *   is faster than the camera period, this is normally the next frame, so
 *   object tracking runs one frame behind SLAM tracking.
 *
 *   Frames whose segmentation was dropped or failed are not delivered.
 *   Gaps in the frame sequence are therefore expected; the reason for each
 *   gap is recorded in semantic_frames.csv.
 *
 * Coordinates
 *   image and segmentation.labels are in original input-image coordinates.
 *   ObjectFeature::keypoint is in the tracked image, which can be resized
 *   from the input image by the SLAM settings. Each feature's instance label
 *   was sampled at the keypoint after the label image was resized to the
 *   tracked image size (nearest neighbour).
 *
 *   depth and camera are in tracked-image coordinates as well. Masks and
 *   boxes map onto them by the ratio of camera.imageSize to the input image
 *   size.
 *
 * Pose and map points
 *   Tcw and the map point positions are copied when tracking of this frame
 *   finished. Later bundle adjustment or loop closure does not update them.
 */

namespace project_object {

struct ObjectFeature {
    // Distorted keypoint in the tracked image (Frame::mvKeys).
    cv::KeyPoint keypoint;

    // Undistorted keypoint position (Frame::mvKeysUn).
    cv::Point2f undistorted;

    // RGB-D depth in metres; -1 when unavailable or for monocular input.
    float depth = -1.0f;

    // Index into ObjectFrameObservation::segmentation.instances.
    // 0 is background. -1 means the keypoint could not be sampled.
    // Labels are undilated, so features on an object boundary may be
    // background here but still excluded by the dilated semantic mask.
    int instance = -1;

    // MapPoint::mnId of this feature's inlier match, or -1 if unmatched.
    long mapPoint = -1;

    // World position of the matched map point when this frame was tracked.
    Eigen::Vector3f worldPosition = Eigen::Vector3f::Zero();

    // Semantic classification of the matched map point at tracking time.
    project_filtering::PointClassification pointClass =
        project_filtering::PointClassification::Unknown;

    bool hasMapPoint() const { return mapPoint >= 0; }
};

// Pinhole calibration of the tracked image, as used by ORB-SLAM3 tracking
// (Tracking::mK and mDistCoef).
struct ObjectCamera {
    float fx = 0.0f;
    float fy = 0.0f;
    float cx = 0.0f;
    float cy = 0.0f;

    // OpenCV distortion coefficients (k1, k2, p1, p2[, k3]) of the tracked
    // image; all zero when ORB-SLAM3 does not undistort.
    cv::Mat distortion;

    // Size of the tracked image, which can differ from the input image.
    cv::Size imageSize;

    bool isValid() const {
        return fx > 0.0f && fy > 0.0f && imageSize.area() > 0;
    }
};

struct ObjectFrameObservation {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    // ORB-SLAM3 Frame::mnId and SLAM timestamp in seconds.
    unsigned long frame = 0;
    double timestamp = 0.0;

    // Map that was active when this frame was tracked.
    unsigned long map = 0;

    // KeyFrame::mnId created from this frame, or -1 if none.
    long keyframe = -1;

    // KeyFrame::mnId of the frame's reference keyframe when it was tracked,
    // or -1 if it had none. Recorded so measurements can later be anchored
    // to keyframes instead of the world frame.
    long referenceKeyframe = -1;

    // Tracking state was OK for this frame.
    bool tracked = false;

    // Tcw holds the frame pose estimated by tracking only when hasPose is true.
    bool hasPose = false;
    Sophus::SE3f Tcw;

    // Frame being tracked when this observation was delivered.
    unsigned long deliveredFrame = 0;

    // Inference time, and time from submission to delivery.
    double inferenceMs = 0.0;
    double latencyMs = 0.0;

    project_filtering::InstanceSegmentation segmentation;

    // The original input image of this frame, as passed to System::Track*
    // (colour or grayscale, before any SLAM resize). Shares the buffer
    // copied for segmentation: treat it as read-only and clone before
    // modifying. Empty if the observation was built without an image.
    cv::Mat image;

    // Calibration of the tracked image.
    ObjectCamera camera;

    // RGB-D only: depth registered to the tracked image, CV_32FC1 in metres
    // (Z along the optical axis), 0 where the sensor gave no depth. Same
    // size as camera.imageSize. Empty for other sensors. Shares the buffer
    // tracked by SLAM: read-only.
    cv::Mat depth;

    // One entry per keypoint of the frame, in Frame keypoint order.
    std::vector<ObjectFeature> features;
};

// Receives every delivered observation, in increasing frame order.
//
// consume() runs on the SLAM tracking thread while the map-update lock is
// held, so implementations should copy or enqueue the observation and return
// quickly. Heavy object tracking work belongs on its own thread.
class ObjectObservationSink {
public:
    virtual ~ObjectObservationSink() = default;
    virtual void consume(ObjectFrameObservation&& observation) = 0;

    // Optional annotated image of the latest processed observation, shown by
    // the viewer in place of the segmentation preview. Called from the
    // viewer thread, so implementations must be thread-safe. Empty when the
    // sink has nothing to show.
    virtual cv::Mat latestPreview() { return cv::Mat(); }
};

}  // namespace project_object

#endif  /* OBJECT_FRAME_OBSERVATION_H_ */
