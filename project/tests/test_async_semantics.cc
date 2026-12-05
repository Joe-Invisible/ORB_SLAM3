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

class ControlledFilter : public FrameFilter {
public:
    FilterResult process(const FrameContext& frame) override {
        std::unique_lock<std::mutex> lock(mutex_);
        if (frame.image.at<unsigned char>(0, 0) == 1) {
            blocked_ = true;
            wake_.notify_one();
            if (!wake_.wait_for(lock, 5s, [this] { return released_; })) {
                throw std::runtime_error("Timed out waiting for test to release inference");
            }
        }
        calls_.push_back(frame.image.at<unsigned char>(0, 0));
        if (calls_.back() == 4) {
            return {};
        }
        cv::Mat mask = cv::Mat::zeros(frame.image.size(), CV_8UC1);
        mask.colRange(2, 4).setTo(255);
        return {mask};
    }

    void waitUntilBlocked() {
        std::unique_lock<std::mutex> lock(mutex_);
        require(wake_.wait_for(lock, 5s, [this] { return blocked_; }), "Worker did not start inference");
    }

    void release() {
        std::lock_guard<std::mutex> lock(mutex_);
        released_ = true;
        wake_.notify_one();
    }

    std::vector<int> calls() {
        std::lock_guard<std::mutex> lock(mutex_);
        return calls_;
    }

private:
    std::mutex mutex_;
    std::condition_variable wake_;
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

void testWorker(const std::string& path) {
    auto provider = std::make_unique<ControlledFilter>();
    auto* control = provider.get();
    AsyncSemantics worker(std::move(provider), path, true);
    require(worker.latestPreview().empty(), "Preview should start empty");
    const std::vector<cv::KeyPoint> keys = {{0.f, 0.f, 1.f}, {1.f, 0.f, 1.f}, {2.f, 0.f, 1.f}};
    const auto submit = [&](unsigned long id) {
        cv::Mat image(4, 4, CV_8UC1, cv::Scalar(id));
        worker.submit({1, id, id * 2, 0.0}, image, {2, 2}, keys);
        image.setTo(99); // Worker must own the original pixels.
    };

    submit(1);
    control->waitUntilBlocked();
    worker.invalidate();
    submit(2);
    submit(3);
    control->release();

    std::unique_ptr<AsyncSemantics::Result> result;
    const auto deadline = AsyncSemantics::Clock::now() + 5s;
    while (!result && AsyncSemantics::Clock::now() < deadline) {
        result = worker.takeResult();
        std::this_thread::sleep_for(1ms);
    }
    require(result && result->input.keyframe == 3, "Expected newest keyframe after invalidation");
    require(control->calls() == std::vector<int>({1, 3}), "Expected one pending job and an owned image copy");
    const std::vector<SemanticObservation> expected = {
        SemanticObservation::Background, SemanticObservation::Masked, SemanticObservation::Unobserved
    };
    require(result->observations == expected, "Expected sampling in resized feature coordinates");
    worker.report(*result, "applied", 9, 2, 1);
    const cv::Mat preview = worker.latestPreview();
    require(preview.cols == 4 && preview.rows > 4, "Preview should retain the original image dimensions");
    const cv::Vec3b background = preview.at<cv::Vec3b>(preview.rows - 1, 0);
    const cv::Vec3b masked = preview.at<cv::Vec3b>(preview.rows - 1, 3);
    require(background == cv::Vec3b(3, 3, 3) && masked[2] > masked[1],
            "Preview should tint only mask pixels in the original image");
    worker.invalidate();
    require(worker.latestPreview().empty(), "Reset should clear the preview");
    submit(4);
    const auto emptyDeadline = AsyncSemantics::Clock::now() + 5s;
    while (control->calls().size() < 3 && AsyncSemantics::Clock::now() < emptyDeadline) {
        std::this_thread::sleep_for(1ms);
    }
    require(control->calls().size() == 3, "Expected empty-mask inference");
    submit(5);
    result.reset();
    while (!result && AsyncSemantics::Clock::now() < emptyDeadline) {
        result = worker.takeResult();
        std::this_thread::sleep_for(1ms);
    }
    require(result && result->input.keyframe == 5, "An empty mask must produce no observations");
    worker.report(*result, "applied", 12, 2, 1);
    worker.stop();

    std::ifstream log(path + "/semantic_keyframes.csv");
    const std::string text{std::istreambuf_iterator<char>(log), std::istreambuf_iterator<char>()};
    require(text.find(",map_changed,") != std::string::npos, "Expected a logged invalidated job");
    require(text.find(",superseded_pending,") != std::string::npos, "Expected a logged dropped job");
    require(text.find(",applied,") != std::string::npos, "Expected a logged applied result");
    require(text.find(",inference_failed,") != std::string::npos, "Expected a logged empty mask");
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
    std::remove((path + "/semantic_keyframes.csv").c_str());
    rmdir(directory);
    return result;
}
