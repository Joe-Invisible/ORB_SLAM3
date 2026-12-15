#include "project/object/ObjectTrackingConfig.h"

#include <opencv2/core/persistence.hpp>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <unistd.h>

using project_filtering::InstanceSegmentation;
using project_object::ObjectFrameObservation;
using project_object::ObjectTracking;
using project_object::ObjectTrackingConfig;

namespace {

void Require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <typename Operation>
void RequireInvalid(Operation operation, const std::string& message) {
    bool rejected = false;
    try {
        operation();
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    Require(rejected, message);
}

// Feeds every argument to the config, as the apps' parsers do. Returns the
// arguments it did not recognise.
std::vector<std::string> Parse(ObjectTrackingConfig& config, std::vector<std::string> arguments) {
    std::vector<char*> argv;
    for (std::string& argument : arguments) {
        argv.push_back(&argument[0]);
    }

    std::vector<std::string> unrecognised;
    const int argc = static_cast<int>(argv.size());
    for (int i = 0; i < argc; ++i) {
        if (!config.consumeArgument(argc, argv.data(), i)) {
            unrecognised.push_back(argv[i]);
        }
    }
    return unrecognised;
}

// A frame with one 20x20 person whose box starts at column left.
ObjectFrameObservation PersonFrame(unsigned long frame, int left) {
    ObjectFrameObservation observation;
    observation.frame = frame;
    observation.image = cv::Mat(50, 200, CV_8UC3, cv::Scalar::all(0));
    observation.segmentation = InstanceSegmentation(cv::Size(200, 50));
    const cv::Mat full(20, 20, CV_8UC1, cv::Scalar(255));
    observation.segmentation.setNextInstanceLabel(cv::Rect(left, 10, 20, 20), full, 0, 0.9f);
    return observation;
}

// Track IDs of object_tracks.csv, in row order. The track ID is the fourth
// column: sequence,frame,slam_timestamp_s,track,...
std::vector<int> LoggedTrackIds(const std::string& directory) {
    std::ifstream log(directory + "/object_tracks.csv");
    Require(static_cast<bool>(log), "object_tracks.csv exists");

    std::string line;
    std::getline(log, line);  // header

    std::vector<int> ids;
    while (std::getline(log, line)) {
        std::stringstream row(line);
        std::string field;
        for (int column = 0; column <= 3; ++column) {
            std::getline(row, field, ',');
        }
        ids.push_back(std::stoi(field));
    }
    return ids;
}

void TestDefaults() {
    ObjectTrackingConfig config;
    const std::vector<std::string> rest = Parse(config, {"--async-semantics", "--no-viewer"});

    Require(rest.size() == 2, "Other options are left to the caller");
    Require(!config.enabled, "Disabled by default");
    config.validate(false);
    Require(config.create("/nonexistent", false) == nullptr, "No sink when disabled");
}

void TestParsing() {
    ObjectTrackingConfig config;
    const std::vector<std::string> rest = Parse(config, {
        "--object-tracking", "--object-min-iou", "0.5", "--other",
        "--object-max-misses", "4", "--object-max-frame-gap", "20", "--object-queue", "3"});

    Require(rest.size() == 1 && rest[0] == "--other", "Values are consumed with their options");
    Require(config.enabled, "--object-tracking enables tracking");
    Require(std::fabs(config.match.minIoU - 0.5f) < 1e-6f, "--object-min-iou");
    Require(config.tracks.maxMisses == 4, "--object-max-misses");
    Require(config.tracks.maxFrameGap == 20, "--object-max-frame-gap");
    Require(config.maxQueuedFrames == 3, "--object-queue");
    config.validate(true);
}

void TestRejectsBadInput() {
    const std::vector<std::vector<std::string>> malformed = {
        {"--object-min-iou"},
        {"--object-min-iou", "abc"},
        {"--object-min-iou", "0.5x"},
        {"--object-max-misses", "-1"},
        {"--object-max-misses", "2.5"},
        {"--object-max-frame-gap", "0"},
        {"--object-queue", "0"},
    };
    for (const std::vector<std::string>& arguments : malformed) {
        ObjectTrackingConfig config;
        RequireInvalid([&]() { Parse(config, arguments); },
                       "Malformed value must be rejected: " + arguments[0]);
    }

    ObjectTrackingConfig withoutAsync;
    Parse(withoutAsync, {"--object-tracking"});
    RequireInvalid([&]() { withoutAsync.validate(false); },
                   "--object-tracking requires --async-semantics");

    ObjectTrackingConfig optionsOnly;
    Parse(optionsOnly, {"--object-max-misses", "3"});
    RequireInvalid([&]() { optionsOnly.validate(true); },
                   "Tuning options require --object-tracking");

    ObjectTrackingConfig iouOutOfRange;
    Parse(iouOutOfRange, {"--object-tracking", "--object-min-iou", "1.5"});
    RequireInvalid([&]() { iouOutOfRange.validate(true); }, "IoU above 1 must be rejected");
}

// The created sink uses the configured matcher threshold: a person moving 2
// columns per frame has IoU 0.82, which continues a track at the default
// 0.3 but not at 0.9.
void TestCreateAppliesOptions(const std::string& directory) {
    for (const char* minIoU : {"0.3", "0.9"}) {
        ObjectTrackingConfig config;
        Parse(config, {"--object-tracking", "--object-min-iou", minIoU});

        const std::shared_ptr<ObjectTracking> tracking = config.create(directory, false);
        Require(tracking != nullptr, "A sink is created when enabled");

        tracking->consume(PersonFrame(1, 10));
        tracking->consume(PersonFrame(2, 12));
        tracking->stop();

        Require(tracking->latestPreview().empty(), "No preview without a viewer");

        const std::vector<int> ids = LoggedTrackIds(directory);
        const std::vector<int> expected =
            std::string(minIoU) == "0.3" ? std::vector<int>{1, 1} : std::vector<int>{1, 2};
        Require(ids == expected,
                std::string("Track IDs with --object-min-iou ") + minIoU);
    }
}

void TestMetadata(const std::string& directory) {
    ObjectTrackingConfig config;
    Parse(config, {"--object-tracking", "--object-min-iou", "0.4", "--object-max-frame-gap", "15"});

    const std::string path = directory + "/object_tracking_config.json";
    config.writeMetadata(path);

    cv::FileStorage metadata(path, cv::FileStorage::READ);
    Require(metadata.isOpened(), "Metadata is readable JSON");
    Require(std::string(metadata["matcher"]) == "box_iou", "Matcher name recorded");
    Require(std::fabs(static_cast<float>(metadata["min_iou"]) - 0.4f) < 1e-6f, "min_iou recorded");
    Require(static_cast<int>(metadata["max_frame_gap"]) == 15, "max_frame_gap recorded");
    Require(static_cast<int>(metadata["max_misses"]) == 2, "Default max_misses recorded");
}

}  // namespace

int main() {
    char directory[] = "/tmp/orb-object-config-test-XXXXXX";
    if (!mkdtemp(directory)) {
        std::cerr << "test_object_tracking_config: cannot create a temporary directory\n";
        return 1;
    }
    const std::string path(directory);

    int result = 0;
    try {
        TestDefaults();
        TestParsing();
        TestRejectsBadInput();
        TestCreateAppliesOptions(path);
        TestMetadata(path);
        std::cout << "test_object_tracking_config passed" << std::endl;
    } catch (const std::exception& error) {
        std::cerr << "test_object_tracking_config failed: " << error.what() << std::endl;
        result = 1;
    }

    std::remove((path + "/object_frames.csv").c_str());
    std::remove((path + "/object_tracks.csv").c_str());
    std::remove((path + "/object_tracking_config.json").c_str());
    rmdir(directory);
    return result;
}
