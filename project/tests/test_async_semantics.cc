#include "project/filtering/AsyncSemantics.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>

#include <unistd.h>

using namespace project_filtering;
using namespace std::chrono_literals;

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

// Returns a fixed mask and instance label in columns 2-3 of a 4x4 image.
// The first pixel of each image carries its frame ID, so the test can see
// which frames reached inference. Frame 6 returns an empty mask (failure).
class ControlledFilter : public FrameFilter {
public:
    FilterResult process(const FrameContext& frame) override {
        std::unique_lock<std::mutex> lock(mutex_);
        const int id = frame.image.at<unsigned char>(0, 0);
        if (id == blockOn_) {
            blocked_ = true;
            wake_.notify_all();
            if (!wake_.wait_for(lock, 5s, [this] { return released_; })) {
                throw std::runtime_error("Timed out waiting for test to release inference");
            }
        }
        calls_.push_back(id);
        wake_.notify_all();
        if (id == 6) {
            return {};
        }

        FilterResult result;
        result.exclusionMask = cv::Mat::zeros(frame.image.size(), CV_8UC1);
        result.exclusionMask.colRange(2, 4).setTo(255);

        result.instances = InstanceSegmentation(frame.image.size());
        const cv::Rect box(2, 0, 2, 4);
        const cv::Mat owned(box.size(), CV_8UC1, cv::Scalar(1));
        result.instances.setNextInstanceLabel(box, owned, 0, 0.9f);
        return result;
    }

    void blockOn(int id) {
        std::lock_guard<std::mutex> lock(mutex_);
        blockOn_ = id;
        blocked_ = false;
        released_ = false;
    }

    void waitUntilBlocked() {
        std::unique_lock<std::mutex> lock(mutex_);
        require(wake_.wait_for(lock, 5s, [this] { return blocked_; }), "Worker did not start inference");
    }

    void release() {
        std::lock_guard<std::mutex> lock(mutex_);
        released_ = true;
        wake_.notify_all();
    }

    void waitForCalls(std::size_t count) {
        std::unique_lock<std::mutex> lock(mutex_);
        require(wake_.wait_for(lock, 5s, [&] { return calls_.size() >= count; }),
                "Worker did not finish the expected inferences");
    }

    std::vector<int> calls() {
        std::lock_guard<std::mutex> lock(mutex_);
        return calls_;
    }

private:
    std::mutex mutex_;
    std::condition_variable wake_;
    int blockOn_ = -1;
    bool blocked_ = false;
    bool released_ = false;
    std::vector<int> calls_;
};

void testBelief() {
    using Observation = SemanticObservation;
    using Classification = PointClassification;
    SemanticBelief belief;
    require(belief.motionProbability() == 0.5, "Prior must be neutral");
    require(!belief.observe(1, Observation::Unobserved), "Missing labels must supply no evidence");
    require(belief.observe(1, Observation::Masked), "Expected first vote");
    require(!belief.observe(1, Observation::Masked), "Repeated keyframe counted twice");
    require(belief.classification() == Classification::Unknown, "One mask must leave a point unknown");

    SemanticBelief duplicate;
    duplicate.observe(1, Observation::Background);
    duplicate.observe(2, Observation::Masked);
    belief.merge(duplicate);
    require(belief.classification() == Classification::Dynamic, "Two independent masks must reject");
    require(belief.motionProbability() > 0.94, "A conflicting duplicate must preserve the survivor vote");

    for (unsigned long id = 3; id <= 12; ++id) {
        belief.observe(id, Observation::Background);
    }
    require(belief.classification() == Classification::Static, "Belief must recover with background evidence");
}

std::string ReadFile(const std::string& path) {
    std::ifstream file(path);
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

// Polls until the worker has finished every submitted job up to lastFrame.
std::vector<SemanticFrameResult> TakeResults(AsyncSemantics& worker, unsigned long lastFrame,
                                             std::size_t expected) {
    std::vector<SemanticFrameResult> results;
    const auto deadline = AsyncSemantics::Clock::now() + 5s;
    while (results.size() < expected && AsyncSemantics::Clock::now() < deadline) {
        for (auto& result : worker.takeResults(lastFrame)) {
            results.push_back(std::move(result));
        }
        std::this_thread::sleep_for(1ms);
    }
    require(results.size() == expected, "Unexpected number of results");
    return results;
}

void testWorker(const std::string& path) {
    using Status = SemanticFrameStatus;

    auto provider = std::make_unique<ControlledFilter>();
    auto* control = provider.get();
    AsyncSemantics worker(std::move(provider), path, true);
    require(worker.latestPreview().empty(), "Preview should start empty");

    // The 4x4 image is sampled at keypoints in a 2x2 feature image.
    const std::vector<cv::KeyPoint> keys = {{0.f, 0.f, 1.f}, {1.f, 0.f, 1.f}, {2.f, 0.f, 1.f}};
    const auto submit = [&](unsigned long id) {
        cv::Mat image(4, 4, CV_8UC1, cv::Scalar(id));
        worker.submit({id, 0.1 * id}, image, {2, 2}, keys);
        image.setTo(99); // Worker must own the original pixels.
    };

    // Overload: frame 1 blocks inference while frames 2-6 arrive.
    control->blockOn(1);
    submit(1);
    control->waitUntilBlocked();
    submit(2);
    worker.markKeyFrame(2, 7, 20);
    submit(3);
    submit(4);
    submit(5);   // Four waiting: drops 3, the oldest unprotected job.
    worker.retain(4);
    submit(6);   // Drops 5; 2 and 4 are protected.
    control->release();
    control->waitForCalls(4);
    require(control->calls() == std::vector<int>({1, 2, 4, 6}),
            "Expected FIFO inference of kept frames on owned image copies");

    auto results = TakeResults(worker, 4, 4);
    const std::vector<unsigned long> frames = {
        results[0].input.frame, results[1].input.frame, results[2].input.frame, results[3].input.frame
    };
    require(frames == std::vector<unsigned long>({1, 2, 3, 4}),
            "Results must be limited to lastFrame and sorted by frame");
    require(results[0].status == Status::Segmented && results[1].status == Status::Segmented &&
            results[2].status == Status::DroppedOverload && results[3].status == Status::Segmented,
            "Expected only frame 3 to be dropped up to frame 4");

    const std::vector<SemanticObservation> expectedObservations = {
        SemanticObservation::Background, SemanticObservation::Masked, SemanticObservation::Unobserved
    };
    require(results[0].observations == expectedObservations,
            "Expected mask sampling in resized feature coordinates");
    require(results[0].keypointInstances == std::vector<int>({0, 1, -1}),
            "Expected instance label sampling in resized feature coordinates");
    require(results[0].segmentation.count() == 1, "Expected the instance table with the result");
    require(results[2].observations.empty(), "A dropped frame must carry no observations");

    AsyncSemantics::FrameSummary summary;
    summary.keyframe = 20;
    worker.reportFrame(results[1], "segmented", 3, summary);
    worker.reportKeyFrame(results[1], 7, 20, "applied", 3, 2, 1);
    worker.reportFrame(results[2], SemanticFrameStatusName(results[2].status), -1, {});

    results = TakeResults(worker, 10, 2);
    require(results[0].input.frame == 5 && results[0].status == Status::DroppedOverload,
            "Expected protected frames to push the drop to frame 5");
    require(results[1].input.frame == 6 && results[1].status == Status::InferenceFailed,
            "An empty mask must be reported as failed inference");

    const cv::Mat preview = worker.latestPreview();
    require(preview.cols == 4 && preview.rows > 4, "Preview should retain the original image dimensions");
    const cv::Vec3b background = preview.at<cv::Vec3b>(preview.rows - 1, 0);
    const cv::Vec3b masked = preview.at<cv::Vec3b>(preview.rows - 1, 3);
    require(background == cv::Vec3b(4, 4, 4) && masked[2] > masked[1],
            "Preview should show the latest segmented frame, tinting only mask pixels");

    // Reset: waiting and in-flight jobs are discarded and logged.
    control->blockOn(7);
    submit(7);
    control->waitUntilBlocked();
    submit(8);
    worker.markKeyFrame(8, 7, 21);
    worker.invalidate();
    require(worker.latestPreview().empty(), "Reset should clear the preview");
    control->release();
    submit(9);
    results = TakeResults(worker, 100, 1);
    require(results[0].input.frame == 9 && results[0].status == Status::Segmented,
            "Only work submitted after the reset should be returned");
    require(!worker.latestPreview().empty(), "Preview should resume after the reset");
    worker.stop();

    const std::string frameLog = ReadFile(path + "/semantic_frames.csv");
    require(frameLog.find("\n7,") != std::string::npos &&
            frameLog.find("\n8,") != std::string::npos &&
            frameLog.find(",map_changed,") != std::string::npos,
            "Expected logged in-flight and waiting frames discarded by the reset");
    require(frameLog.find(",segmented,20,") != std::string::npos,
            "Expected a reported segmented keyframe frame");
    require(frameLog.find(",dropped_overload,") != std::string::npos,
            "Expected a reported overload drop");

    const std::string keyframeLog = ReadFile(path + "/semantic_keyframes.csv");
    require(keyframeLog.find("7,21,8,") != std::string::npos &&
            keyframeLog.find(",map_changed,") != std::string::npos,
            "Expected the marked keyframe discarded by the reset");
    require(keyframeLog.find("7,20,2,") != std::string::npos &&
            keyframeLog.find(",applied,") != std::string::npos,
            "Expected a reported applied keyframe");
}

}  // namespace

int main() {
    char directory[] = "/tmp/orb-async-test-XXXXXX";
    if (!mkdtemp(directory)) {
        return 1;
    }
    const std::string path(directory);
    int result = 0;
    try {
        testBelief();
        testWorker(path);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        result = 1;
    }
    std::remove((path + "/semantic_tracking.csv").c_str());
    std::remove((path + "/semantic_frames.csv").c_str());
    std::remove((path + "/semantic_keyframes.csv").c_str());
    rmdir(directory);
    return result;
}
