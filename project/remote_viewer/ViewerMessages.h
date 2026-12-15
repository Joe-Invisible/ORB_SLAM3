#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <opencv2/core/mat.hpp>

namespace project_remote_viewer {

// Wire format shared with web/viewer.js.
//
// Status messages are JSON text. Binary messages start with a four-letter
// tag naming their content:
//
//   "FRAM"  JPEG of the tracked frame with features drawn on it
//   "PREV"  JPEG of the segmentation or object-track preview
//   "MAPD"  map snapshot, laid out as
//             uint32  point count N
//             uint32  keyframe count K
//             uint32  edge count E
//             uint32  reserved, 0
//             float32 point positions        [N][3]   x, y, z
//             float32 keyframe poses         [K][12]  3x4 camera-to-world, row-major
//             uint32  graph edges            [E][2]   keyframe indices
//             uint8   point colours          [N][3]   red, green, blue
//
// Every array before the colours starts on a 4-byte boundary, so the page
// reads them as typed arrays without copying. Numbers are little-endian,
// which both this x86 machine and the ARM devices running the page use.
//
// Coordinates are ORB-SLAM3 world coordinates: the frame of the first
// keyframe (gravity-aligned once an inertial map is initialised), with the
// camera convention x right, y down, z forward.

struct MapSnapshot {
    std::vector<float> pointPositions;          // 3 per point
    std::vector<std::uint8_t> pointColors;      // 3 per point
    std::vector<float> keyframePoses;           // 12 per keyframe
    std::vector<std::uint32_t> edges;           // 2 per edge

    std::size_t pointCount() const { return pointPositions.size() / 3; }
    std::size_t keyframeCount() const { return keyframePoses.size() / 12; }
    std::size_t edgeCount() const { return edges.size() / 2; }
};

struct StatusSnapshot {
    int trackingState = -1;                 // Tracking::eTrackingState
    std::array<float, 12> cameraPose{};     // 3x4 camera-to-world, row-major
    std::size_t keyframes = 0;
    std::size_t mapPoints = 0;
    unsigned long frames = 0;               // frames tracked so far
    bool semantics = false;                 // whether points carry semantic colours
};

// Name of a Tracking::eTrackingState value, for display.
const char* TrackingStateName(int state);

// Throws std::invalid_argument if the arrays disagree on the counts.
std::string EncodeMap(const MapSnapshot& map);

std::string EncodeStatus(const StatusSnapshot& status);

// Tag followed by the image as JPEG. The image must be 8-bit grey or BGR.
std::string EncodeJpeg(const char (&tag)[5], const cv::Mat& image, int quality);

}  // namespace project_remote_viewer
