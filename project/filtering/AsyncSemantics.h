#pragma once

#include "FrameFilter.h"
#include "SemanticBelief.h"

#include <chrono>
#include <condition_variable>
#include <fstream>
#include <memory>
#include <mutex>
#include <thread>

namespace project_filtering {

class AsyncSemantics {
public:
    using Clock = std::chrono::steady_clock;

    struct KeyFrameInput {
        unsigned long map;
        unsigned long keyframe;
        unsigned long frame;
        double timestamp;
    };

    struct Result {
        KeyFrameInput input;
        Clock::time_point submitted;
        double inferenceMs = 0.0;
        std::vector<SemanticObservation> observations;
    };

    AsyncSemantics(std::unique_ptr<FrameFilter> filter, const std::string& outputDir,
                   bool previewEnabled = false);
    ~AsyncSemantics();

    void submit(KeyFrameInput input, const cv::Mat& image, cv::Size featureImageSize,
                const std::vector<cv::KeyPoint>& keypoints);
    std::unique_ptr<Result> takeResult();
    // The published image is immutable. Copies share its pixels.
    cv::Mat latestPreview();
    void deferResult(std::unique_ptr<Result> result);
    void report(const Result& result, const char* status, long appliedFrame = -1,
                int updated = 0, int dynamic = 0);
    void reportTracking(unsigned long frame, double timestamp, int staticPoints,
                        int unknownPoints, int dynamicPoints, int dynamicCandidates);
    void invalidate();
    void stop();

private:
    struct Job {
        Result result;
        cv::Mat image;
        cv::Size featureImageSize;
        std::vector<cv::KeyPoint> keypoints;
        unsigned long generation;
    };

    void run();
    void writeResult(const Result& result, const char* status, long appliedFrame,
                     int updated, int dynamic);

    std::unique_ptr<FrameFilter> filter_;
    std::ofstream resultsLog_;
    std::ofstream trackingLog_;
    std::mutex mutex_;
    std::mutex stopMutex_;
    std::condition_variable wake_;
    std::unique_ptr<Job> pending_;
    std::unique_ptr<Result> ready_;
    const bool previewEnabled_;
    cv::Mat latestPreview_;
    unsigned long generation_ = 0;
    bool stopping_ = false;
    std::thread worker_;
};

}  // namespace project_filtering
