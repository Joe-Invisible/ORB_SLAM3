#pragma once

namespace ORB_SLAM3 {
class Frame;
class Atlas;
}

namespace project_analysis {

// Enabled explicitly with ORB_SLAM3_REPROJECTION_LOG=1. Tracking calls this
// while holding its map-update lock, after pose optimization and before late
// outlier-pointer cleanup. No SLAM state is changed by either function.
void LogTrackingReprojection(ORB_SLAM3::Frame& frame, int trackingState, long mapId);

// Called only after worker threads have stopped. Records surviving keyframe
// observations using their final poses and final MapPoint coordinates.
void LogFinalMapReprojection(ORB_SLAM3::Atlas& atlas);

}  // namespace project_analysis
