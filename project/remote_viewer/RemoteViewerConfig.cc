#include "RemoteViewerConfig.h"

#include <cstdlib>
#include <iostream>
#include <sstream>
#include <stdexcept>

#ifndef ORB_REMOTE_VIEWER_WEB_ROOT
#error "ORB_REMOTE_VIEWER_WEB_ROOT must name the directory holding the viewer page"
#endif

namespace project_remote_viewer {

namespace {

constexpr double kMaxFps = 60.0;

double ParseNumber(const std::string& option, const std::string& value) {
    char* end = nullptr;
    const double number = std::strtod(value.c_str(), &end);
    if (value.empty() || end != value.c_str() + value.size()) {
        throw std::invalid_argument(option + " needs a number, got '" + value + "'");
    }
    return number;
}

}  // namespace

bool RemoteViewerConfig::consumeArgument(int argc, char** argv, int& index) {
    const std::string option = argv[index];

    if (option == "--remote-viewer") {
        enabled = true;
        return true;
    }

    const bool takesValue = option == "--remote-viewer-port" ||
                            option == "--remote-viewer-fps";
    if (!takesValue) {
        return false;
    }

    if (++index >= argc) {
        throw std::invalid_argument(option + " requires a value");
    }
    const std::string value = argv[index];
    const double number = ParseNumber(option, value);
    hasOptions = true;

    if (option == "--remote-viewer-port") {
        if (number < 1 || number > 65535 || number != static_cast<int>(number)) {
            throw std::invalid_argument("--remote-viewer-port must be a whole number from 1 to 65535");
        }
        options.port = static_cast<unsigned short>(number);
    } else {
        if (number <= 0 || number > kMaxFps) {
            throw std::invalid_argument("--remote-viewer-fps must be above 0 and at most 60");
        }
        options.fps = number;
    }
    return true;
}

void RemoteViewerConfig::validate() const {
    if (hasOptions && !enabled) {
        throw std::invalid_argument("Remote viewer options require --remote-viewer");
    }
}

std::unique_ptr<RemoteViewer> RemoteViewerConfig::start(ORB_SLAM3::System& system) const {
    if (!enabled) {
        return nullptr;
    }
    RemoteViewerOptions viewerOptions = options;
    viewerOptions.webRoot = ORB_REMOTE_VIEWER_WEB_ROOT;

    std::unique_ptr<RemoteViewer> viewer(new RemoteViewer(system, viewerOptions));
    viewer->start();
    std::cout << "Remote viewer: open one of these in a browser on the same network\n"
              << viewer->describeAddresses() << std::flush;
    return viewer;
}

bool RemoteViewerConfig::waitForViewer(const RemoteViewer& viewer,
                                       const std::function<bool()>& keepWaiting) const {
    std::cout << "Waiting for a viewer page to connect (Ctrl+C to quit)..." << std::endl;
    const bool connected = viewer.waitForClient(keepWaiting);
    std::cout << (connected ? "Viewer connected; starting.\n" : "Stopped while waiting.\n")
              << std::flush;
    return connected;
}

std::string RemoteViewerUsage() {
    const RemoteViewerOptions defaults;
    std::ostringstream usage;
    usage << "  --remote-viewer            Serve the viewer to a browser on another device "
             "instead of opening local windows; waits for a page to connect\n"
          << "  --remote-viewer-port N     TCP port of the remote viewer (default: "
          << defaults.port << ")\n"
          << "  --remote-viewer-fps X      Frame and status updates per second (default: "
          << defaults.fps << ", map: " << defaults.mapFps << ")\n";
    return usage.str();
}

}  // namespace project_remote_viewer
