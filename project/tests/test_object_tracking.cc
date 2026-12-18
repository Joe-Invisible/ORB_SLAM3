#include "project/object/BoxIoUMatcher.h"
#include "project/object/ObjectTracking.h"

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <unistd.h>

using project_filtering::InstanceSegmentation;
using project_object::BoxIoUMatcher;
using project_object::ObjectFeature;
using project_object::ObjectFrameObservation;
using project_object::ObjectMatcher;
using project_object::ObjectTracking;
using project_object::ObjectTrackingOptions;
using project_object::ObjectTrackList;
using project_object::ObjectTrackManager;
using project_object::TrackMatch;

namespace {

constexpr int Person = 0;

const cv::Size ImageSize(200, 50);

void Require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void RequireEqual(long actual, long expected, const std::string& message) {
    if (actual != expected) {
        throw std::runtime_error(message + ": expected " + std::to_string(expected) +
                                 ", got " + std::to_string(actual));
    }
}

void RequireEqual(const std::string& actual, const std::string& expected,
                  const std::string& message) {
    if (actual != expected) {
        throw std::runtime_error(message + ": expected '" + expected + "', got '" + actual + "'");
    }
}

// ---------------------------------------------------------------------------
// Input observations

// A segmented frame with one person whose 20x20 box starts at column left.
// Two features lie on the person, one of them with a map point.
ObjectFrameObservation PersonFrame(unsigned long frame, int left = 10) {
    ObjectFrameObservation observation;
    observation.frame = frame;
    observation.timestamp = 1000.0 + 0.1 * static_cast<double>(frame);
    observation.map = 3;
    observation.image = cv::Mat(ImageSize, CV_8UC3, cv::Scalar(0, 0, 0));
    observation.segmentation = InstanceSegmentation(ImageSize);

    const cv::Mat full(20, 20, CV_8UC1, cv::Scalar(255));
    observation.segmentation.setNextInstanceLabel(cv::Rect(left, 10, 20, 20), full, Person, 0.9f);

    ObjectFeature withMapPoint;
    withMapPoint.instance = 1;
    withMapPoint.mapPoint = 42;
    ObjectFeature withoutMapPoint;
    withoutMapPoint.instance = 1;
    ObjectFeature background;
    background.instance = 0;

    observation.features = {withMapPoint, withoutMapPoint, background};
    return observation;
}

// A delivered frame whose segmentation has no label image.
ObjectFrameObservation UnsegmentedFrame(unsigned long frame) {
    ObjectFrameObservation observation;
    observation.frame = frame;
    observation.timestamp = 1000.0 + 0.1 * static_cast<double>(frame);
    return observation;
}

// ---------------------------------------------------------------------------
// A box IoU matcher the test can pause or break on chosen frames.

struct MatcherControl {
    std::mutex mutex;
    std::condition_variable wake;

    unsigned long blockOnFrame = 0;   // 0: never block
    unsigned long breakOnFrame = 0;   // 0: never break
    bool blocked = false;
    bool released = false;

    std::vector<unsigned long> framesSeen;

    // Waits until the worker is paused inside match().
    void waitUntilBlocked() {
        std::unique_lock<std::mutex> lock(mutex);
        const bool paused = wake.wait_for(lock, std::chrono::seconds(5),
                                          [this]() { return blocked; });
        Require(paused, "Worker did not reach the blocking frame");
    }

    void release() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            released = true;
        }
        wake.notify_all();
    }
};

class ControlledMatcher : public ObjectMatcher {
public:
    explicit ControlledMatcher(std::shared_ptr<MatcherControl> control) :
        control_(std::move(control)) {}

    std::string name() const override { return "controlled"; }

    std::vector<TrackMatch> match(const ObjectTrackList& tracks,
                                  const ObjectFrameObservation& frame,
                                  const project_object::ObjectMeasurementList& measurements) override {
        {
            std::unique_lock<std::mutex> lock(control_->mutex);
            control_->framesSeen.push_back(frame.frame);

            if (frame.frame == control_->blockOnFrame) {
                control_->blocked = true;
                control_->wake.notify_all();

                const bool released = control_->wake.wait_for(
                    lock, std::chrono::seconds(5), [this]() { return control_->released; });
                if (!released) {
                    throw std::runtime_error("Timed out waiting for the test to release");
                }
            }

            if (frame.frame == control_->breakOnFrame) {
                TrackMatch invalid;
                invalid.track = 99;
                invalid.instance = 1;
                return {invalid};
            }
        }

        return boxes_.match(tracks, frame, measurements);
    }

private:
    std::shared_ptr<MatcherControl> control_;
    BoxIoUMatcher boxes_;
};

ObjectTrackManager ControlledManager(std::shared_ptr<MatcherControl> control) {
    std::unique_ptr<ObjectMatcher> matcher(new ControlledMatcher(std::move(control)));
    return ObjectTrackManager(std::move(matcher));
}

ObjectTrackManager BoxIoUManager() {
    return ObjectTrackManager(std::unique_ptr<ObjectMatcher>(new BoxIoUMatcher()));
}

// ---------------------------------------------------------------------------
// CSV reading

class Csv {
public:
    explicit Csv(const std::string& path) {
        std::ifstream file(path);
        Require(static_cast<bool>(file), "Cannot open " + path);

        std::string line;
        std::getline(file, line);
        const std::vector<std::string> header = Split(line);
        for (std::size_t i = 0; i < header.size(); ++i) {
            columns_[header[i]] = i;
        }

        while (std::getline(file, line)) {
            rows_.push_back(Split(line));
        }
    }

    std::size_t rows() const { return rows_.size(); }

    const std::string& at(std::size_t row, const std::string& column) const {
        auto found = columns_.find(column);
        Require(found != columns_.end(), "No column " + column);
        Require(row < rows_.size(), "No row " + std::to_string(row));
        return rows_[row].at(found->second);
    }

    long number(std::size_t row, const std::string& column) const {
        return std::stol(at(row, column));
    }

private:
    static std::vector<std::string> Split(const std::string& line) {
        std::vector<std::string> fields;
        std::stringstream stream(line);
        std::string field;
        while (std::getline(stream, field, ',')) {
            fields.push_back(field);
        }
        return fields;
    }

    std::map<std::string, std::size_t> columns_;
    std::vector<std::vector<std::string>> rows_;
};

// ---------------------------------------------------------------------------
// Tests. Each one stops its sink before reading the logs, and the next test
// overwrites them.

void TestTracksMovingObject(const std::string& directory) {
    ObjectTracking tracking(BoxIoUManager(), directory);

    for (unsigned long frame = 1; frame <= 4; ++frame) {
        tracking.consume(PersonFrame(frame, 10 + 2 * static_cast<int>(frame)));
    }
    tracking.consume(UnsegmentedFrame(5));
    tracking.stop();

    const ObjectTracking::Statistics statistics = tracking.statistics();
    RequireEqual(statistics.received, 5, "Received");
    RequireEqual(statistics.tracked, 4, "Tracked");
    RequireEqual(statistics.noSegmentation, 1, "Without segmentation");
    RequireEqual(statistics.dropped, 0, "Dropped");
    RequireEqual(statistics.sequences, 1, "Sequences");

    const Csv frames(directory + "/object_frames.csv");
    RequireEqual(frames.rows(), 5, "Frame rows");
    RequireEqual(frames.at(0, "status"), "tracked", "Frame 1 status");
    RequireEqual(frames.number(0, "created"), 1, "Frame 1 creates the track");
    RequireEqual(frames.number(1, "matched"), 1, "Frame 2 continues the track");
    RequireEqual(frames.number(1, "map"), 3, "Map column");
    RequireEqual(frames.at(1, "slam_timestamp_s"), "1000.2", "Timestamp column");
    RequireEqual(frames.at(4, "status"), "no_segmentation", "Frame 5 status");

    const Csv tracks(directory + "/object_tracks.csv");
    RequireEqual(tracks.rows(), 4, "One track row per segmented instance");
    for (std::size_t row = 0; row < tracks.rows(); ++row) {
        RequireEqual(tracks.number(row, "track"), 1, "Same track in every frame");
        RequireEqual(tracks.number(row, "hits"), static_cast<long>(row) + 1, "Hits");
    }
    RequireEqual(tracks.number(0, "created"), 1, "First row creates the track");
    RequireEqual(tracks.number(1, "created"), 0, "Later rows continue it");
    RequireEqual(tracks.number(3, "box_x"), 18, "Box of frame 4");
    RequireEqual(tracks.number(3, "features"), 2, "Features on the instance");
    RequireEqual(tracks.number(3, "map_points"), 1, "Features with map points");
}

// While the worker is paused on frame 1, frames 2-5 arrive with room for
// only two in the queue: the two oldest are dropped.
void TestOverloadDropsOldest(const std::string& directory) {
    auto control = std::make_shared<MatcherControl>();
    control->blockOnFrame = 1;

    ObjectTrackingOptions options;
    options.maxQueuedFrames = 2;
    ObjectTracking tracking(ControlledManager(control), directory, options);

    tracking.consume(PersonFrame(1));
    control->waitUntilBlocked();

    for (unsigned long frame = 2; frame <= 5; ++frame) {
        tracking.consume(PersonFrame(frame));
    }
    control->release();
    tracking.stop();

    const ObjectTracking::Statistics statistics = tracking.statistics();
    RequireEqual(statistics.received, 5, "Received");
    RequireEqual(statistics.dropped, 2, "Dropped");
    RequireEqual(statistics.tracked, 3, "Tracked");

    const std::vector<unsigned long> expectedSeen = {1, 4, 5};
    Require(control->framesSeen == expectedSeen, "Matcher saw frames 1, 4 and 5 only");

    const Csv frames(directory + "/object_frames.csv");
    const std::vector<std::string> expectedStatus = {
        "tracked", "dropped_overload", "dropped_overload", "tracked", "tracked"};
    RequireEqual(frames.rows(), 5, "Every received frame is logged");
    for (std::size_t row = 0; row < frames.rows(); ++row) {
        RequireEqual(frames.number(row, "frame"), static_cast<long>(row) + 1, "Frame order");
        RequireEqual(frames.at(row, "status"), expectedStatus[row], "Frame status");
    }
    RequireEqual(frames.number(1, "instances"), -1, "Dropped rows have no counts");

    const Csv tracks(directory + "/object_tracks.csv");
    RequireEqual(tracks.rows(), 3, "Track rows");
    RequireEqual(tracks.number(1, "track"), 1, "Track survives the dropped frames");
    RequireEqual(tracks.number(2, "track"), 1, "Track survives the dropped frames");
}

// A full ORB-SLAM3 reset restarts frame IDs; the sink starts a new sequence
// with fresh tracks.
void TestFrameRenumbering(const std::string& directory) {
    ObjectTracking tracking(BoxIoUManager(), directory);

    tracking.consume(PersonFrame(10));
    tracking.consume(PersonFrame(11));
    tracking.consume(PersonFrame(1));
    tracking.consume(PersonFrame(2));
    tracking.stop();

    RequireEqual(tracking.statistics().sequences, 2, "Sequences");
    RequireEqual(tracking.statistics().failed, 0, "Renumbering is not a failure");

    const Csv tracks(directory + "/object_tracks.csv");
    const long expectedSequence[] = {0, 0, 1, 1};
    const long expectedTrack[] = {1, 1, 2, 2};
    RequireEqual(tracks.rows(), 4, "Track rows");
    for (std::size_t row = 0; row < tracks.rows(); ++row) {
        RequireEqual(tracks.number(row, "sequence"), expectedSequence[row], "Sequence");
        RequireEqual(tracks.number(row, "track"), expectedTrack[row], "Track");
    }
}

// A matcher error fails one frame; tracking continues with the next.
void TestMatcherFailure(const std::string& directory) {
    auto control = std::make_shared<MatcherControl>();
    control->breakOnFrame = 2;

    ObjectTracking tracking(ControlledManager(control), directory);
    tracking.consume(PersonFrame(1));
    tracking.consume(PersonFrame(2));
    tracking.consume(PersonFrame(3));
    tracking.stop();

    RequireEqual(tracking.statistics().failed, 1, "Failed frames");
    RequireEqual(tracking.statistics().tracked, 2, "Tracked frames");

    const Csv frames(directory + "/object_frames.csv");
    RequireEqual(frames.at(1, "status"), "failed", "Frame 2 status");
    RequireEqual(frames.at(2, "status"), "tracked", "Frame 3 status");

    const Csv tracks(directory + "/object_tracks.csv");
    RequireEqual(tracks.rows(), 2, "No track rows for the failed frame");
    RequireEqual(tracks.number(1, "frame"), 3, "Second row is frame 3");
    RequireEqual(tracks.number(1, "track"), 1, "Track continues after the failure");
    RequireEqual(tracks.number(1, "hits"), 2, "The failed frame is not a hit");
}

void TestConsumeAfterStop(const std::string& directory) {
    ObjectTracking tracking(BoxIoUManager(), directory);
    tracking.consume(PersonFrame(1));
    tracking.stop();

    tracking.consume(PersonFrame(2));
    tracking.stop();

    RequireEqual(tracking.statistics().received, 1, "Observations after stop are ignored");
}

// The preview shows the latest tracked frame with a header strip above it.
// It is rendered only when enabled.
void TestPreview(const std::string& directory) {
    ObjectTracking withoutPreview(BoxIoUManager(), directory);
    withoutPreview.consume(PersonFrame(1));
    withoutPreview.stop();
    Require(withoutPreview.latestPreview().empty(), "No preview unless enabled");

    ObjectTrackingOptions options;
    options.renderPreview = true;
    ObjectTracking tracking(BoxIoUManager(), directory, options);
    tracking.consume(PersonFrame(1));
    tracking.consume(PersonFrame(2, 12));
    tracking.consume(UnsegmentedFrame(3));
    tracking.stop();

    const cv::Mat preview = tracking.latestPreview();
    Require(preview.type() == CV_8UC3, "Preview is BGR");
    Require(preview.cols == ImageSize.width && preview.rows == ImageSize.height + 30,
            "Preview is the frame plus a 30-row header");

    // The person of frame 2 spans columns 12-31 and image rows 10-29, i.e.
    // preview rows 40-59. The input image is black, so any colour there
    // comes from the track fill.
    const cv::Vec3b inside = preview.at<cv::Vec3b>(50, 22);
    Require(inside != cv::Vec3b(0, 0, 0), "The tracked instance is filled");
    Require(preview.at<cv::Vec3b>(75, 150) == cv::Vec3b(0, 0, 0), "Background is not filled");
}

void TestInvalidConstruction(const std::string& directory) {
    ObjectTrackingOptions noQueue;
    noQueue.maxQueuedFrames = 0;

    bool rejected = false;
    try {
        ObjectTracking tracking(BoxIoUManager(), directory, noQueue);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    Require(rejected, "A zero-length queue must be rejected");

    rejected = false;
    try {
        ObjectTracking tracking(BoxIoUManager(), directory + "/missing/directory");
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    Require(rejected, "An unwritable output directory must be rejected");
}

}  // namespace

int main() {
    char directory[] = "/tmp/orb-object-tracking-test-XXXXXX";
    if (!mkdtemp(directory)) {
        std::cerr << "test_object_tracking: cannot create a temporary directory\n";
        return 1;
    }
    const std::string path(directory);

    int result = 0;
    try {
        TestTracksMovingObject(path);
        TestOverloadDropsOldest(path);
        TestFrameRenumbering(path);
        TestMatcherFailure(path);
        TestConsumeAfterStop(path);
        TestPreview(path);
        TestInvalidConstruction(path);
        std::cout << "test_object_tracking passed" << std::endl;
    } catch (const std::exception& error) {
        std::cerr << "test_object_tracking failed: " << error.what() << std::endl;
        result = 1;
    }

    std::remove((path + "/object_frames.csv").c_str());
    std::remove((path + "/object_tracks.csv").c_str());
    rmdir(directory);
    return result;
}
