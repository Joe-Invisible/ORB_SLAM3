#pragma once

#include "LiveTypes.h"
#include "project/filtering/FrameFilter.h"
#include "project/object/ObjectTracking.h"
#include "project/remote_viewer/RemoteViewerConfig.h"

#include <System.h>
#include <Tracking.h>

#include <cstddef>
#include <fstream>
#include <functional>
#include <memory>
#include <string>
#include <vector>

// ORB-SLAM3 consumer for LiveFrame. Acquisition and recording know nothing
// about this class, so the same live source can be record-only or SLAM+record.
class OrbSlamRunner {
public:
    OrbSlamRunner(LiveSensorMode sensor,
                  const std::string& vocabulary_path,
                  const std::string& settings_path,
                  bool use_viewer,
                  const std::string& output_dir);
    ~OrbSlamRunner();

    OrbSlamRunner(const OrbSlamRunner&) = delete;
    OrbSlamRunner& operator=(const OrbSlamRunner&) = delete;

    // renderPreview draws the latest segmented frame for a local or remote
    // viewer; it applies to async semantics only.
    void setFrameFilter(std::unique_ptr<project_filtering::FrameFilter> filter,
                        bool observeOnly = false, bool asyncSemantics = false,
                        bool renderPreview = false);

    // Feeds per-frame object observations to tracking. Requires async
    // semantics, set before the first frame. finish() stops the tracking
    // after SLAM shuts down.
    void setObjectTracking(std::shared_ptr<project_object::ObjectTracking> tracking);

    // Serves the viewer to a browser when the config enables it. Throws if
    // the port cannot be bound. finish() stops it after SLAM shuts down.
    // Then blocks until a page connects or keepWaiting() returns false;
    // returns false only in the latter case.
    bool startRemoteViewer(const project_remote_viewer::RemoteViewerConfig& config,
                           const std::function<bool()>& keepWaiting);
    bool process(const LiveFrame& frame);
    void finish();

    std::size_t frameCount() const { return frame_count_; }

private:
    static ORB_SLAM3::System::eSensor toOrbSensor(LiveSensorMode sensor);
    static const char* trackingStateName(int state);
    static double seconds(std::int64_t timestamp_ns);
    static std::string joinPath(const std::string& a, const std::string& b);
    static void makeDirectories(const std::string& path);

    std::vector<ORB_SLAM3::IMU::Point>
    convertImu(const std::vector<LiveImuSample>& input) const;

    void updateDiagnostics(double timestamp_s,
                           double frame_dt_ms,
                           double tracking_time_ms);
    void printSummary() const;

    std::unique_ptr<project_filtering::FrameFilter> filter_;
    bool observe_filter_ = false;
    std::shared_ptr<project_object::ObjectTracking> object_tracking_;
    LiveSensorMode sensor_;
    std::string output_dir_;
    std::unique_ptr<ORB_SLAM3::System> slam_;
    // Reads slam_, so it is declared after it and destroyed first.
    std::unique_ptr<project_remote_viewer::RemoteViewer> remote_viewer_;
    std::ofstream stats_file_;

    bool finished_ = false;
    std::size_t frame_count_ = 0;
    double previous_timestamp_s_ = 0.0;

    std::vector<double> tracking_times_ms_;
    std::size_t slow_tracking_frames_ = 0;

    std::size_t tracking_interruptions_ = 0;
    std::size_t significant_loss_episodes_ = 0;
    std::size_t brief_interruptions_ = 0;
    std::size_t recovered_episodes_ = 0;
    std::size_t failed_recovery_episodes_ = 0;

    bool loss_episode_active_ = false;
    double loss_start_timestamp_s_ = 0.0;
    std::size_t loss_start_frame_ = 0;
    int previous_state_ = ORB_SLAM3::Tracking::NO_IMAGES_YET;
};
