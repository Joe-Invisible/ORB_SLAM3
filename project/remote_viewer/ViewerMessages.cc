#include "ViewerMessages.h"

#include <opencv2/imgcodecs.hpp>

#include <cstring>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace project_remote_viewer {

namespace {

void AppendUint32(std::string& out, std::uint32_t value) {
    const char bytes[4] = {
        static_cast<char>(value & 0xFF),
        static_cast<char>((value >> 8) & 0xFF),
        static_cast<char>((value >> 16) & 0xFF),
        static_cast<char>((value >> 24) & 0xFF),
    };
    out.append(bytes, 4);
}

// Copies the array as it lies in memory, which is little-endian here.
template <typename T>
void AppendArray(std::string& out, const std::vector<T>& values) {
    if (values.empty()) {
        return;
    }
    out.append(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(T));
}

}  // namespace

const char* TrackingStateName(int state) {
    switch (state) {
        case -1: return "System not ready";
        case 0: return "No images yet";
        case 1: return "Not initialised";
        case 2: return "Tracking";
        case 3: return "Recently lost";
        case 4: return "Lost";
        case 5: return "Tracking (KLT)";
    }
    return "Unknown";
}

std::string EncodeMap(const MapSnapshot& map) {
    if (map.pointPositions.size() % 3 != 0 || map.keyframePoses.size() % 12 != 0 ||
        map.edges.size() % 2 != 0) {
        throw std::invalid_argument("Map snapshot arrays are not whole records");
    }
    if (map.pointColors.size() != map.pointPositions.size()) {
        throw std::invalid_argument("Map snapshot needs one colour per point");
    }
    for (const std::uint32_t keyframe : map.edges) {
        if (keyframe >= map.keyframeCount()) {
            throw std::invalid_argument("Map snapshot edge refers to a missing keyframe");
        }
    }

    std::string out;
    out.reserve(20 + map.pointPositions.size() * 4 + map.keyframePoses.size() * 4 +
                map.edges.size() * 4 + map.pointColors.size());
    out.append("MAPD", 4);
    AppendUint32(out, static_cast<std::uint32_t>(map.pointCount()));
    AppendUint32(out, static_cast<std::uint32_t>(map.keyframeCount()));
    AppendUint32(out, static_cast<std::uint32_t>(map.edgeCount()));
    AppendUint32(out, 0);
    AppendArray(out, map.pointPositions);
    AppendArray(out, map.keyframePoses);
    AppendArray(out, map.edges);
    AppendArray(out, map.pointColors);
    return out;
}

std::string EncodeStatus(const StatusSnapshot& status) {
    std::ostringstream json;
    json << std::setprecision(6);
    json << "{\"type\":\"status\""
         << ",\"state\":" << status.trackingState
         << ",\"stateName\":\"" << TrackingStateName(status.trackingState) << '"'
         << ",\"keyframes\":" << status.keyframes
         << ",\"mapPoints\":" << status.mapPoints
         << ",\"frames\":" << status.frames
         << ",\"semantics\":" << (status.semantics ? "true" : "false")
         << ",\"cameraPose\":[";
    for (std::size_t i = 0; i < status.cameraPose.size(); ++i) {
        if (i > 0) {
            json << ',';
        }
        json << status.cameraPose[i];
    }
    json << "]}";
    return json.str();
}

std::string EncodeJpeg(const char (&tag)[5], const cv::Mat& image, int quality) {
    if (image.empty() || image.depth() != CV_8U ||
        (image.channels() != 1 && image.channels() != 3)) {
        throw std::invalid_argument("JPEG encoding needs an 8-bit grey or BGR image");
    }
    std::vector<unsigned char> jpeg;
    if (!cv::imencode(".jpg", image, jpeg, {cv::IMWRITE_JPEG_QUALITY, quality})) {
        throw std::runtime_error("JPEG encoding failed");
    }

    std::string out;
    out.reserve(4 + jpeg.size());
    out.append(tag, 4);
    out.append(reinterpret_cast<const char*>(jpeg.data()), jpeg.size());
    return out;
}

}  // namespace project_remote_viewer
