#pragma once

// Finds moving objects of any kind in RGB-D images, without knowing their class.
//
// The check stores depth images of earlier views. A surface is moving if it is
// now in a place that earlier views saw to be empty. Places that were hidden
// before are unknown, so uncovered parts of the room are not marked.
//
// Decisions are made for patches of a reduced depth image. Patches in unknown
// places are marked if they continue the plane of a marked patch, which covers
// the rest of a large flat object. A patch stays marked until
// it has stood still for a while, also if the object fills the whole view and
// nothing of the room can be seen.
//
// Related work: DynaSLAM compares the depth of keypoints with earlier keyframes.
// Dynablox marks points that enter space which was free before.
//
// Use, once per image:
//   mask = FindMoving(depth, time, predictedPose, tracked);   before tracking
//   Update(pose, tracked);                                    after tracking
//
// World coordinates are those of the SLAM map. Call MoveWorld() if the map was
// corrected, and ForgetRoom() if a new map was started.

#include <deque>
#include <vector>

#include <Eigen/Core>
#include <opencv2/core.hpp>

#include "sophus/se3.hpp"

namespace project_filtering {

struct DepthMotionOptions {
    // One pixel of the reduced image stands for reduction x reduction pixels.
    int reduction = 4;

    // Depth beyond this distance is ignored, in metres.
    float maxDepth = 6.0f;

    // Two depths differ if the difference exceeds
    // limitBase + limitPerMetre * distance, in metres.
    float limitBase = 0.10f;
    float limitPerMetre = 0.03f;

    // Connected surfaces count only if at least this many of their compared
    // pixels (every fourth one of the reduced image) are in empty space.
    int minEnteredPixels = 25;

    // An object that stood still for this time belongs to the room.
    double stillSeconds = 3.0;

    // In a place that no earlier view saw to be empty, this shorter time is enough.
    double steadySeconds = 0.5;

    // Number of views that cover this time.
    int recentViews = 20;

    // Marks are kept for at most this time while the pose is unknown.
    double maxSecondsWithoutPose = 10.0;

    // A view is stored for longer if the camera moved (metres, radians) or
    // after some time (seconds). The closest ones are compared.
    float viewDistance = 0.10f;
    float viewAngle = 0.14f;
    double viewSeconds = 2.0;
    int comparedViews = 10;

    // Widens the mask, in pixels of the reduced image.
    int widen = 2;
};

class DepthMotionCheck {
public:
    // distortion: k1, k2, p1, p2 and optionally k3.
    DepthMotionCheck(const cv::Matx33f& cameraMatrix, const std::vector<float>& distortion,
                     cv::Size imageSize, const DepthMotionOptions& options);

    // Returns the mask of moving surfaces: CV_8UC1, 255 is moving, size of the
    // input image. depth is CV_32F in metres, 0 where unknown.
    // tracked is false if the pose is unknown: marks are then only carried over.
    cv::Mat FindMoving(const cv::Mat& depth, double time, const Sophus::SE3f& worldToCamera, bool tracked);

    // Learns from the same image once its pose is known.
    void Update(const Sophus::SE3f& worldToCamera, bool tracked);

    void MoveWorld(const Sophus::SE3f& newFromOld);
    void ForgetRoom();

    // Share of the image that is marked, for logs.
    float MovingShare() const { return movingShare_; }
    std::size_t StoredViews() const { return views_.size(); }

private:
    struct View {
        double time;
        Sophus::SE3f worldToCamera;
        cv::Mat depth;   // reduced, CV_32F
        cv::Mat moving;  // reduced, CV_8U
    };

    // What an earlier view saw in some place.
    enum class Seen { Unknown, Empty, RoomSurface, MovingSurface };

    // Part of a connected surface inside one block of the image.
    struct Patch {
        int pixels = 0;
        int markedBefore = 0;  // pixels marked in the last image
        int covered = 0;       // pixels that are closer than in the last image

        int compared = 0;      // pixels compared with earlier views, of these:
        int entered = 0;       // in a place that was empty
        int known = 0;         // on a known surface of the room
        int steady = 0;        // in the same place for a short time
        int still = 0;         // in the same place in all recent views

        Eigen::Vector3f centre = Eigen::Vector3f::Zero();  // camera coordinates
        Eigen::Vector3f normal = Eigen::Vector3f::Zero();

        bool moving = false;
        bool released = false;        // stood still for long enough
        std::vector<int> neighbours;  // on the same surface
    };

    bool Project(const Eigen::Vector3f& cameraPoint, int& x, int& y) const;
    float DepthLimit(float depth) const;
    Seen LookUp(const View& view, const Eigen::Vector3f& worldPoint) const;
    std::vector<const View*> ClosestViews() const;

    void ReduceDepth(const cv::Mat& depth);
    cv::Mat FindEdges() const;
    cv::Mat FindSurfaces() const;
    void DividePatches();
    void FitPlanes();
    void CompareWithViews();
    void CompareWithLastImage();
    void DecideMoving();
    std::vector<bool> FindEntered() const;
    bool OnSamePlane(const Patch& a, const Patch& b) const;
    void SpreadOnPlanes(const std::vector<bool>& showsRoom);
    void CompleteMarkedPlanes();
    cv::Mat MovingPixels() const;
    cv::Mat FillUnknownDepth(const cv::Mat& moving) const;
    void ForgetEmptySpace();
    void StoreView();

    DepthMotionOptions options_;
    cv::Matx33f cameraMatrix_;
    std::vector<float> distortion_;
    cv::Size imageSize_;
    cv::Size size_;                      // of the reduced image
    std::vector<Eigen::Vector3f> rays_;  // viewing direction per reduced pixel, z = 1
    float maxSquaredRadius_ = 0.0f;      // of the rays

    std::deque<View> views_;
    std::deque<View> recent_;

    // Current image
    double time_ = 0.0;
    double lastTrackedTime_ = 0.0;
    Sophus::SE3f worldToCamera_;
    bool tracked_ = false;
    cv::Mat depth_;    // reduced, CV_32F
    cv::Mat patches_;  // reduced, CV_32S: patch number, -1 where the depth is unknown
    std::vector<Patch> patchList_;
    float movingShare_ = 0.0f;

    // Last image
    cv::Mat lastDepth_;
    cv::Mat lastMoving_;  // reduced, CV_8U, without widening
};

}  // namespace project_filtering
