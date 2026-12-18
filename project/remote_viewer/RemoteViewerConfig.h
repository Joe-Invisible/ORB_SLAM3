#pragma once

#include "RemoteViewer.h"

#include <functional>
#include <memory>
#include <string>

namespace ORB_SLAM3 {
class System;
}

namespace project_remote_viewer {

// Command-line options shared by the dataset player and the live runner.
//
//   --remote-viewer            Serve the viewer to a browser instead of
//                              opening local windows, and wait for a page
//                              to connect before processing
//   --remote-viewer-port N     TCP port (default 8080)
//   --remote-viewer-fps X      Frame and status updates per second
struct RemoteViewerConfig {
    bool enabled = false;
    RemoteViewerOptions options;
    bool hasOptions = false;

    // Consumes argv[index], and its value if it takes one, when it is a remote
    // viewer option; returns false otherwise. Throws std::invalid_argument for
    // a missing or malformed value.
    bool consumeArgument(int argc, char** argv, int& index);

    // Throws std::invalid_argument if options are given without --remote-viewer.
    void validate() const;

    // Creates and starts the viewer, printing the addresses to open, or
    // returns null when disabled.
    std::unique_ptr<RemoteViewer> start(ORB_SLAM3::System& system) const;

    // Prints a notice and blocks until a page connects to viewer, so a run
    // is watched from its start. Returns true once connected, or false as
    // soon as keepWaiting() returns false (for example after Ctrl+C).
    bool waitForViewer(const RemoteViewer& viewer,
                       const std::function<bool()>& keepWaiting) const;
};

std::string RemoteViewerUsage();

}  // namespace project_remote_viewer
