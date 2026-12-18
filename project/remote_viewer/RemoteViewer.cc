#include "RemoteViewer.h"

#include "ViewerMessages.h"

#include "Atlas.h"
#include "FrameDrawer.h"
#include "KeyFrame.h"
#include "Map.h"
#include "MapDrawer.h"
#include "MapPoint.h"
#include "System.h"
#include "Tracking.h"
#include "project/filtering/SemanticColors.h"

#include <arpa/inet.h>
#include <ifaddrs.h>
#include <net/if.h>
#include <netinet/in.h>

#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace project_remote_viewer {

namespace {

using Clock = std::chrono::steady_clock;

// Stop logging after this many collector errors, so a persistent failure
// does not flood the console at the update rate.
constexpr int kMaxReportedErrors = 5;

std::shared_ptr<const std::string> Share(std::string message) {
    return std::make_shared<const std::string>(std::move(message));
}

// Row-major 3x4 [R | t] of a camera-to-world pose.
void AppendPose(const Sophus::SE3f& Twc, float* out) {
    const Eigen::Matrix<float, 3, 4> matrix = Twc.matrix3x4();
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 4; ++column) {
            out[row * 4 + column] = matrix(row, column);
        }
    }
}

}  // namespace

RemoteViewer::RemoteViewer(ORB_SLAM3::System& system, RemoteViewerOptions options)
    : system_(system),
      options_(options),
      server_([&options]() {
          ServerOptions serverOptions;
          serverOptions.port = options.port;
          serverOptions.webRoot = options.webRoot;
          return serverOptions;
      }()) {
    if (options_.fps <= 0.0 || options_.mapFps <= 0.0) {
        throw std::invalid_argument("Remote viewer update rates must be positive");
    }
}

RemoteViewer::~RemoteViewer() {
    stop();
}

void RemoteViewer::start() {
    if (started_) {
        throw std::logic_error("RemoteViewer already started");
    }
    server_.start();
    started_ = true;
    thread_ = std::thread(&RemoteViewer::run, this);
}

void RemoteViewer::stop() {
    if (!started_) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stopping_ = true;
    }
    wake_.notify_all();
    if (thread_.joinable()) {
        thread_.join();
    }
    server_.stop();
    started_ = false;
}

unsigned short RemoteViewer::port() const {
    return server_.port();
}

bool RemoteViewer::waitForClient(const std::function<bool()>& keepWaiting) const {
    const auto pollPeriod = std::chrono::milliseconds(100);

    while (server_.clientCount() == 0) {
        if (!keepWaiting()) {
            return false;
        }
        std::this_thread::sleep_for(pollPeriod);
    }
    return true;
}

std::string RemoteViewer::describeAddresses() const {
    std::ostringstream text;
    ifaddrs* interfaces = nullptr;
    if (getifaddrs(&interfaces) == 0) {
        for (ifaddrs* entry = interfaces; entry != nullptr; entry = entry->ifa_next) {
            if (entry->ifa_addr == nullptr || entry->ifa_addr->sa_family != AF_INET) {
                continue;
            }
            if ((entry->ifa_flags & IFF_UP) == 0 || (entry->ifa_flags & IFF_LOOPBACK) != 0) {
                continue;
            }
            char address[INET_ADDRSTRLEN] = {};
            const auto* ipv4 = reinterpret_cast<const sockaddr_in*>(entry->ifa_addr);
            inet_ntop(AF_INET, &ipv4->sin_addr, address, sizeof(address));
            text << "  http://" << address << ':' << port() << "  (" << entry->ifa_name << ")\n";
        }
        freeifaddrs(interfaces);
    }
    text << "  http://localhost:" << port() << "  (this machine)\n";
    return text.str();
}

void RemoteViewer::run() {
    const auto period = std::chrono::duration_cast<Clock::duration>(
        std::chrono::duration<double>(1.0 / options_.fps));
    const auto mapPeriod = std::chrono::duration_cast<Clock::duration>(
        std::chrono::duration<double>(1.0 / options_.mapFps));

    Clock::time_point nextTick = Clock::now();
    Clock::time_point nextMap = nextTick;

    while (true) {
        {
            std::unique_lock<std::mutex> lock(mutex_);
            if (wake_.wait_until(lock, nextTick, [this]() { return stopping_; })) {
                return;
            }
        }
        nextTick += period;
        const Clock::time_point now = Clock::now();
        if (nextTick < now) {
            // Fell behind, for example while the machine was busy: skip the
            // missed ticks instead of running them back to back.
            nextTick = now + period;
        }

        const std::size_t clients = server_.clientCount();
        if (clients == 0) {
            lastClientCount_ = 0;
            continue;
        }
        if (clients > lastClientCount_) {
            // A page connected: send everything now, even if unchanged.
            lastFrameCount_ = 0;
            lastPreview_.release();
            nextMap = now;
        }
        lastClientCount_ = clients;

        try {
            publishFrame();
        } catch (const std::exception& error) {
            reportError("frame", error);
        }
        try {
            publishPreview();
        } catch (const std::exception& error) {
            reportError("preview", error);
        }
        try {
            publishStatus();
        } catch (const std::exception& error) {
            reportError("status", error);
        }
        if (now >= nextMap) {
            nextMap = now + mapPeriod;
            try {
                publishMap();
            } catch (const std::exception& error) {
                reportError("map", error);
            }
        }
    }
}

void RemoteViewer::publishFrame() {
    const ORB_SLAM3::System::ViewerSources sources = system_.GetViewerSources();
    const unsigned long frameCount = sources.frameDrawer->UpdateCount();
    if (frameCount == 0 || frameCount == lastFrameCount_) {
        return;
    }
    lastFrameCount_ = frameCount;

    const cv::Mat image = sources.frameDrawer->DrawFrame(sources.tracker->GetImageScale());
    server_.publish(Channel::Frame, Share(EncodeJpeg("FRAM", image, options_.jpegQuality)), true);
}

void RemoteViewer::publishPreview() {
    const ORB_SLAM3::System::ViewerSources sources = system_.GetViewerSources();
    cv::Mat preview = sources.tracker->LatestObjectFrame();
    if (preview.empty()) {
        preview = sources.tracker->LatestSegmentedFrame();
    }
    // Each new preview is a new image, and holding the last one keeps its
    // buffer from being reused, so comparing data pointers detects a change.
    if (preview.empty() || preview.data == lastPreview_.data) {
        return;
    }
    lastPreview_ = preview;
    server_.publish(Channel::Preview, Share(EncodeJpeg("PREV", preview, options_.jpegQuality)), true);
}

void RemoteViewer::publishStatus() {
    const ORB_SLAM3::System::ViewerSources sources = system_.GetViewerSources();

    StatusSnapshot status;
    status.trackingState = system_.GetTrackingState();
    AppendPose(sources.mapDrawer->GetCurrentCameraPose(), status.cameraPose.data());
    status.frames = sources.frameDrawer->UpdateCount();
    status.semantics = sources.tracker->AsyncSemanticsEnabled();

    ORB_SLAM3::Map* map = sources.atlas->GetCurrentMap();
    if (map != nullptr) {
        status.keyframes = map->KeyFramesInMap();
        status.mapPoints = map->MapPointsInMap();
    }
    server_.publish(Channel::Status, Share(EncodeStatus(status)), false);
}

// Mirrors MapDrawer::DrawMapPoints and DrawKeyFrames for the active map.
void RemoteViewer::publishMap() {
    const ORB_SLAM3::System::ViewerSources sources = system_.GetViewerSources();
    ORB_SLAM3::Map* map = sources.atlas->GetCurrentMap();
    if (map == nullptr) {
        return;
    }

    MapSnapshot snapshot;

    // Points: semantic colours when available, otherwise black, with the
    // tracker's current local map in red as in the Pangolin viewer.
    const bool semanticColors = sources.tracker->AsyncSemanticsEnabled();
    std::set<ORB_SLAM3::MapPoint*> referencePoints;
    if (!semanticColors) {
        const std::vector<ORB_SLAM3::MapPoint*> references = map->GetReferenceMapPoints();
        referencePoints.insert(references.begin(), references.end());
    }

    const std::vector<ORB_SLAM3::MapPoint*> points = map->GetAllMapPoints();
    snapshot.pointPositions.reserve(points.size() * 3);
    snapshot.pointColors.reserve(points.size() * 3);
    for (ORB_SLAM3::MapPoint* point : points) {
        if (point == nullptr || point->isBad()) {
            continue;
        }
        project_filtering::SemanticColor color = {0, 0, 0};
        if (semanticColors) {
            color = project_filtering::ColorForPoint(point->SemanticClassification());
        } else if (referencePoints.count(point) > 0) {
            color = {255, 0, 0};
        }

        const Eigen::Vector3f position = point->GetWorldPos();
        snapshot.pointPositions.insert(snapshot.pointPositions.end(),
                                       {position.x(), position.y(), position.z()});
        snapshot.pointColors.insert(snapshot.pointColors.end(),
                                    {color.red, color.green, color.blue});
    }

    // Keyframes and the graph drawn between them: strong covisibility
    // (at least 100 shared points), the spanning tree and loop edges.
    const std::vector<ORB_SLAM3::KeyFrame*> keyframes = map->GetAllKeyFrames();
    std::unordered_map<ORB_SLAM3::KeyFrame*, std::uint32_t> indexOf;
    snapshot.keyframePoses.resize(keyframes.size() * 12);
    for (std::size_t i = 0; i < keyframes.size(); ++i) {
        indexOf[keyframes[i]] = static_cast<std::uint32_t>(i);
        AppendPose(keyframes[i]->GetPoseInverse(), &snapshot.keyframePoses[i * 12]);
    }

    const auto addEdge = [&](std::uint32_t from, ORB_SLAM3::KeyFrame* to) {
        const auto found = indexOf.find(to);
        if (found != indexOf.end()) {
            snapshot.edges.push_back(from);
            snapshot.edges.push_back(found->second);
        }
    };

    for (std::size_t i = 0; i < keyframes.size(); ++i) {
        ORB_SLAM3::KeyFrame* keyframe = keyframes[i];
        const std::uint32_t index = static_cast<std::uint32_t>(i);

        for (ORB_SLAM3::KeyFrame* covisible : keyframe->GetCovisiblesByWeight(100)) {
            // Each covisibility pair appears in both keyframes; keep one.
            if (covisible->mnId > keyframe->mnId) {
                addEdge(index, covisible);
            }
        }
        ORB_SLAM3::KeyFrame* parent = keyframe->GetParent();
        if (parent != nullptr) {
            addEdge(index, parent);
        }
        for (ORB_SLAM3::KeyFrame* loop : keyframe->GetLoopEdges()) {
            if (loop->mnId > keyframe->mnId) {
                addEdge(index, loop);
            }
        }
    }

    server_.publish(Channel::Map, Share(EncodeMap(snapshot)), true);
}

void RemoteViewer::reportError(const char* what, const std::exception& error) {
    if (errorsReported_ >= kMaxReportedErrors) {
        return;
    }
    ++errorsReported_;
    std::cerr << "Remote viewer could not publish the " << what << ": " << error.what();
    if (errorsReported_ == kMaxReportedErrors) {
        std::cerr << " (further errors are not reported)";
    }
    std::cerr << '\n';
}

}  // namespace project_remote_viewer
