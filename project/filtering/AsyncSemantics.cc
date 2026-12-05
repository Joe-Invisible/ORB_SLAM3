#include "AsyncSemantics.h"
#include "SemanticColors.h"

#include <opencv2/imgproc.hpp>
#include <iomanip>
#include <iostream>

namespace project_filtering {

namespace {

cv::Mat RenderKeyFramePreview(const cv::Mat& image, const cv::Mat& mask,
                              const AsyncSemantics::KeyFrameInput& input) {
    cv::Mat bgr;
    if (image.channels() == 1) {
        cv::cvtColor(image, bgr, cv::COLOR_GRAY2BGR);
    } else {
        bgr = image;
    }

    const auto red = ColorForPoint(PointClassification::Dynamic);
    const cv::Scalar maskColor(red.blue, red.green, red.red);
    cv::Mat tinted;
    cv::addWeighted(bgr, 0.55, cv::Mat(bgr.size(), bgr.type(), maskColor), 0.45, 0.0, tinted);

    constexpr int headerHeight = 30;
    cv::Mat preview;
    cv::copyMakeBorder(bgr, preview, headerHeight, 0, 0, 0, cv::BORDER_CONSTANT, cv::Scalar::all(25));
    tinted.copyTo(preview.rowRange(headerHeight, preview.rows), mask);
    const auto label = "Latest segmented keyframe " + std::to_string(input.keyframe) +
                       "  |  Source frame " + std::to_string(input.frame);
    cv::putText(preview, label, {8, 20}, cv::FONT_HERSHEY_SIMPLEX, 0.47,
                cv::Scalar::all(240), 1, cv::LINE_AA);
    return preview;
}

}  // namespace

AsyncSemantics::AsyncSemantics(std::unique_ptr<FrameFilter> filter, const std::string& outputDir,
                               bool previewEnabled)
    : filter_(std::move(filter)),
      resultsLog_(outputDir + "/semantic_keyframes.csv"),
      trackingLog_(outputDir + "/semantic_tracking.csv"),
      previewEnabled_(previewEnabled) {
    if (!filter_ || !resultsLog_ || !trackingLog_) {
        throw std::runtime_error("Cannot initialize async semantics and its CSV logs");
    }
    resultsLog_ << "map,keyframe,source_frame,slam_timestamp_s,status,inference_ms,age_ms,"
                   "applied_frame,age_frames,points_updated,dynamic_points_updated\n";
    trackingLog_ << "frame,slam_timestamp_s,static_matches,unknown_matches,dynamic_matches,"
                    "dynamic_local_candidates_skipped\n";
    worker_ = std::thread(&AsyncSemantics::run, this);
}

AsyncSemantics::~AsyncSemantics() {
    stop();
}

void AsyncSemantics::submit(KeyFrameInput input, const cv::Mat& image, cv::Size featureImageSize,
                            const std::vector<cv::KeyPoint>& keypoints) {
    if (image.empty()) {
        return;
    }
    auto job = std::make_unique<Job>();
    job->result.input = input;
    job->result.submitted = Clock::now();
    job->image = image.clone();
    job->featureImageSize = featureImageSize;
    job->keypoints = keypoints;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stopping_) {
            return;
        }
        if (pending_) {
            writeResult(pending_->result, "superseded_pending", -1, 0, 0);
        }
        job->generation = generation_;
        pending_ = std::move(job);
    }
    wake_.notify_one();
}

std::unique_ptr<AsyncSemantics::Result> AsyncSemantics::takeResult() {
    std::lock_guard<std::mutex> lock(mutex_);
    return std::move(ready_);
}

cv::Mat AsyncSemantics::latestPreview() {
    std::lock_guard<std::mutex> lock(mutex_);
    return latestPreview_;
}

void AsyncSemantics::deferResult(std::unique_ptr<Result> result) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (stopping_ || ready_) {
        writeResult(*result, stopping_ ? "shutdown" : "superseded_result", -1, 0, 0);
    } else {
        ready_ = std::move(result);
    }
}

void AsyncSemantics::report(const Result& result, const char* status, long appliedFrame,
                            int updated, int dynamic) {
    std::lock_guard<std::mutex> lock(mutex_);
    writeResult(result, status, appliedFrame, updated, dynamic);
}

void AsyncSemantics::reportTracking(unsigned long frame, double timestamp, int staticPoints,
                                    int unknownPoints, int dynamicPoints, int dynamicCandidates) {
    std::lock_guard<std::mutex> lock(mutex_);
    trackingLog_ << frame << ',' << std::setprecision(17) << timestamp << ','
                 << staticPoints << ',' << unknownPoints << ',' << dynamicPoints << ','
                 << dynamicCandidates << '\n';
}

void AsyncSemantics::writeResult(const Result& result, const char* status, long appliedFrame,
                                 int updated, int dynamic) {
    const double age = std::chrono::duration<double, std::milli>(Clock::now() - result.submitted).count();
    const auto& input = result.input;
    const long ageFrames = appliedFrame < 0 ? -1 : appliedFrame - static_cast<long>(input.frame);
    resultsLog_ << input.map << ',' << input.keyframe << ',' << input.frame << ','
                << std::setprecision(17) << input.timestamp << ',' << status << ','
                << result.inferenceMs << ',' << age << ',' << appliedFrame << ',' << ageFrames
                << ',' << updated << ',' << dynamic << '\n';
}

void AsyncSemantics::invalidate() {
    std::lock_guard<std::mutex> lock(mutex_);
    ++generation_;
    latestPreview_.release();
    if (pending_) {
        writeResult(pending_->result, "map_changed", -1, 0, 0);
        pending_.reset();
    }
    if (ready_) {
        writeResult(*ready_, "map_changed", -1, 0, 0);
        ready_.reset();
    }
}

void AsyncSemantics::stop() {
    std::lock_guard<std::mutex> stopLock(stopMutex_);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stopping_) {
            return;
        }
        stopping_ = true;
        if (pending_) {
            writeResult(pending_->result, "shutdown", -1, 0, 0);
            pending_.reset();
        }
        if (ready_) {
            writeResult(*ready_, "shutdown", -1, 0, 0);
            ready_.reset();
        }
    }
    wake_.notify_one();
    worker_.join();
    std::lock_guard<std::mutex> lock(mutex_);
    resultsLog_.flush();
    trackingLog_.flush();
}

void AsyncSemantics::run() {
    for (;;) {
        std::unique_ptr<Job> job;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            wake_.wait(lock, [this] { return stopping_ || pending_; });
            if (stopping_) {
                return;
            }
            job = std::move(pending_);
        }

        auto& result = job->result;
        const auto start = Clock::now();
        bool success = false;
        cv::Mat originalMask;
        try {
            cv::Mat mask = filter_->process({job->image, {}, 0}).exclusionMask;
            ValidateMask(mask, job->image.size());
            if (!mask.empty()) {
                if (previewEnabled_) {
                    originalMask = mask;
                }
                if (mask.size() != job->featureImageSize) {
                    cv::resize(mask, mask, job->featureImageSize, 0, 0, cv::INTER_NEAREST);
                }
                result.observations.reserve(job->keypoints.size());
                for (const auto& key : job->keypoints) {
                    if (!std::isfinite(key.pt.x) || !std::isfinite(key.pt.y)) {
                        result.observations.push_back(SemanticObservation::Unobserved);
                        continue;
                    }
                    const int x = cvRound(key.pt.x);
                    const int y = cvRound(key.pt.y);
                    if (x < 0 || x >= mask.cols || y < 0 || y >= mask.rows) {
                        result.observations.push_back(SemanticObservation::Unobserved);
                    } else {
                        result.observations.push_back(mask.at<unsigned char>(y, x)
                            ? SemanticObservation::Masked : SemanticObservation::Background);
                    }
                }
                success = true;
            }
        } catch (const std::exception& error) {
            std::cerr << "Semantic inference failed on keyframe " << result.input.keyframe
                      << ": " << error.what() << '\n';
        }
        result.inferenceMs = std::chrono::duration<double, std::milli>(Clock::now() - start).count();

        cv::Mat preview;
        if (success && !originalMask.empty()) {
            try {
                preview = RenderKeyFramePreview(job->image, originalMask, result.input);
            } catch (const cv::Exception& error) {
                std::cerr << "Could not render keyframe " << result.input.keyframe
                          << ": " << error.what() << '\n';
            }
        }

        std::lock_guard<std::mutex> lock(mutex_);
        if (stopping_ || generation_ != job->generation || !success) {
            const char* status = stopping_ ? "shutdown" :
                (generation_ != job->generation ? "map_changed" : "inference_failed");
            writeResult(result, status, -1, 0, 0);
        } else {
            if (ready_) {
                writeResult(*ready_, "superseded_result", -1, 0, 0);
            }
            if (!preview.empty()) {
                latestPreview_ = std::move(preview);
            }
            ready_ = std::make_unique<Result>(std::move(result));
        }
    }
}

}  // namespace project_filtering
