#pragma once

#include "FrameFilter.h"
#include "SemanticBelief.h"

#include <chrono>
#include <condition_variable>
#include <deque>
#include <fstream>
#include <memory>
#include <mutex>
#include <thread>

namespace project_filtering {

// Input identity of one submitted frame.
struct SemanticFrameInput {
    unsigned long frame;  // ORB-SLAM3 Frame::mnId
    double timestamp;     // SLAM timestamp in seconds
};

enum class SemanticFrameStatus {
    Segmented,
    InferenceFailed,
    DroppedOverload,
};

// Name used for the status in the CSV logs.
const char* SemanticFrameStatusName(SemanticFrameStatus status);

// Outcome of one submitted frame. Every submitted frame yields exactly one
// result, unless invalidate() or stop() discards it first.
struct SemanticFrameResult {
    using Clock = std::chrono::steady_clock;

    SemanticFrameInput input{};
    SemanticFrameStatus status = SemanticFrameStatus::InferenceFailed;
    Clock::time_point submitted;
    double inferenceMs = 0.0;

    // The vectors below have one entry per submitted keypoint, and are filled
    // only when status is Segmented.

    // Membership of the dilated exclusion mask; used for keyframe beliefs.
    std::vector<SemanticObservation> observations;

    // Undilated instance label: index into segmentation.instances,
    // 0 for background, -1 where the keypoint could not be sampled.
    std::vector<int> keypointInstances;

    // Instance labels in original image coordinates. Empty when the provider
    // does not segment instances.
    InstanceSegmentation segmentation;

    // The submitted image, filled only when status is Segmented. Shares the
    // buffer copied at submission, so treat it as read-only.
    cv::Mat image;
};

// Per-frame asynchronous segmentation worker.
//
// Tracking submits every frame before tracking it and drains finished
// results during later frames. One worker thread processes jobs in
// submission order, so Segmented results complete in increasing frame order.
//
// Overload policy: at most MaxPendingFrames jobs wait behind the one in
// inference. A new submission beyond that drops the oldest waiting job that
// is not protected (by markKeyFrame or retain). If every waiting job is
// protected, the oldest is dropped anyway, so latency stays bounded.
// Dropped jobs are returned as DroppedOverload results.
class AsyncSemantics {
public:
    using Clock = SemanticFrameResult::Clock;

    static constexpr std::size_t MaxPendingFrames = 3;

    // Per-frame counts written to semantic_frames.csv by Tracking.
    struct FrameSummary {
        long keyframe = -1;
        bool tracked = false;
        int features = 0;
        int instances = 0;
        int labelledFeatures = 0;
        int labelledMapPoints = 0;
    };

    AsyncSemantics(std::unique_ptr<FrameFilter> filter, const std::string& outputDir,
                   bool previewEnabled = false);
    ~AsyncSemantics();

    // Copies the image and keypoints. Keypoints are in featureImageSize
    // coordinates, which may differ from the image size.
    void submit(SemanticFrameInput input, const cv::Mat& image, cv::Size featureImageSize,
                const std::vector<cv::KeyPoint>& keypoints);

    // Protects a waiting job from overload drops. markKeyFrame also records
    // the keyframe so a discarded job can be logged against it.
    void markKeyFrame(unsigned long frame, unsigned long map, unsigned long keyframe);
    void retain(unsigned long frame);

    // Finished results for frames up to and including lastFrame, sorted by
    // frame. Later frames stay queued for a later call.
    std::vector<SemanticFrameResult> takeResults(unsigned long lastFrame);

    // The published image is immutable. Copies share its pixels.
    cv::Mat latestPreview();

    void reportFrame(const SemanticFrameResult& result, const char* status,
                     long deliveredFrame, const FrameSummary& summary);
    void reportKeyFrame(const SemanticFrameResult& result, unsigned long map,
                        unsigned long keyframe, const char* status, long appliedFrame = -1,
                        int updated = 0, int dynamic = 0);
    void reportTracking(unsigned long frame, double timestamp, int staticPoints,
                        int unknownPoints, int dynamicPoints, int dynamicCandidates);

    // Discards all waiting, in-flight and finished work, for map resets.
    void invalidate();
    void stop();

private:
    struct Job {
        SemanticFrameResult result;
        cv::Mat image;
        cv::Size featureImageSize;
        std::vector<cv::KeyPoint> keypoints;
        unsigned long generation = 0;

        // Protection and keyframe identity; accessed under mutex_.
        bool retained = false;
        long keyframe = -1;
        unsigned long map = 0;
    };

    void run();
    void segment(Job& job, cv::Mat& originalMask);
    Job* findJob(unsigned long frame);
    void dropForOverload();
    void discard(Job& job, const char* status);
    void writeFrameRow(const SemanticFrameResult& result, const char* status,
                       long deliveredFrame, const FrameSummary& summary);
    void writeKeyFrameRow(const SemanticFrameResult& result, unsigned long map,
                          unsigned long keyframe, const char* status, long appliedFrame,
                          int updated, int dynamic);

    std::unique_ptr<FrameFilter> filter_;
    std::ofstream framesLog_;
    std::ofstream keyframesLog_;
    std::ofstream trackingLog_;
    std::mutex mutex_;
    std::mutex stopMutex_;
    std::condition_variable wake_;
    std::deque<std::unique_ptr<Job>> pending_;
    std::unique_ptr<Job> inFlight_;
    // Finished jobs, kept whole so keyframe marks remain available for
    // logging if they are discarded before Tracking takes them.
    std::deque<std::unique_ptr<Job>> finished_;
    const bool previewEnabled_;
    cv::Mat latestPreview_;
    unsigned long generation_ = 0;
    bool stopping_ = false;
    std::thread worker_;
};

}  // namespace project_filtering
