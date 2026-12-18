#pragma once

#include "ViewerServer.h"

#include <opencv2/core/mat.hpp>

#include <chrono>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

namespace ORB_SLAM3 {
class System;
}

namespace project_remote_viewer {

struct RemoteViewerOptions {
    unsigned short port = 8080;
    // Frame, preview and status updates per second.
    double fps = 15.0;
    // Map snapshots per second. The whole active map is sent each time.
    double mapFps = 2.0;
    int jpegQuality = 80;
    std::string webRoot;
};

// Shows a running ORB-SLAM3 system in a web browser on another device.
//
// A collector thread reads what the Pangolin viewer would draw: the tracked
// frame from FrameDrawer, the camera pose from MapDrawer, the active map from
// the Atlas, and the segmentation or object-track preview from Tracking. It
// sends them to connected pages through a ViewerServer. Nothing is drawn on
// this machine except the frame image FrameDrawer annotates.
//
// While no page is connected the collector reads and encodes nothing.
class RemoteViewer {
public:
    // The system must outlive this object, or at least stop().
    RemoteViewer(ORB_SLAM3::System& system, RemoteViewerOptions options);
    ~RemoteViewer();

    RemoteViewer(const RemoteViewer&) = delete;
    RemoteViewer& operator=(const RemoteViewer&) = delete;

    // Starts the server and the collector. Throws std::runtime_error if the
    // port cannot be bound.
    void start();
    // Stops the collector, then the server. Idempotent.
    void stop();

    unsigned short port() const;
    // Addresses a device on the local network can open, one per line.
    std::string describeAddresses() const;

    // Blocks until at least one page is connected, checking every 100 ms.
    // Returns true once a page is connected, or false as soon as
    // keepWaiting() returns false (for example after Ctrl+C).
    bool waitForClient(const std::function<bool()>& keepWaiting) const;

private:
    void run();
    void publishFrame();
    void publishPreview();
    void publishStatus();
    void publishMap();
    void reportError(const char* what, const std::exception& error);

    ORB_SLAM3::System& system_;
    RemoteViewerOptions options_;
    ViewerServer server_;

    std::thread thread_;
    std::mutex mutex_;
    std::condition_variable wake_;
    bool stopping_ = false;
    bool started_ = false;

    // Collector-thread state.
    unsigned long lastFrameCount_ = 0;
    cv::Mat lastPreview_;
    std::size_t lastClientCount_ = 0;
    int errorsReported_ = 0;
};

}  // namespace project_remote_viewer
