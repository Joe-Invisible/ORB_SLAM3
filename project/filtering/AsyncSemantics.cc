#include "AsyncSemantics.h"
#include "SemanticColors.h"
#include "project/visualisation/InstanceOverlay.h"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace project_filtering {

namespace {

// The latest segmented frame with the exclusion mask tinted red. Each
// instance is outlined and tagged with its frame-local label, class and
// score. Labels are not identities: the same object can get another label
// and colour in the next frame.
cv::Mat RenderFramePreview(const cv::Mat& image, const cv::Mat& mask,
                           const SemanticFrameResult& result) {
    namespace vis = project_visualisation;

    cv::Mat bgr = vis::ToBgr(image);

    const auto red = ColorForPoint(PointClassification::Dynamic);
    const cv::Scalar maskColor(red.blue, red.green, red.red);
    cv::Mat tinted;
    cv::addWeighted(bgr, 0.55, cv::Mat(bgr.size(), bgr.type(), maskColor), 0.45, 0.0, tinted);
    tinted.copyTo(bgr, mask);

    const InstanceSegmentation& segmentation = result.segmentation;
    std::vector<vis::InstanceAnnotation> annotations;
    for (std::size_t label = 1; label < segmentation.instances.size(); ++label) {
        const Instance& instance = segmentation.instances[label];

        std::ostringstream text;
        text << '#' << label << ' ' << vis::ClassName(instance.classId) << ' '
             << std::fixed << std::setprecision(2) << instance.score;

        vis::InstanceAnnotation annotation;
        annotation.label = static_cast<int>(label);
        annotation.color = vis::PaletteColor(static_cast<int>(label));
        annotation.text = text.str();
        annotations.push_back(annotation);
    }
    // Thin outlines keep the exclusion tint readable underneath.
    vis::OverlayStyle style;
    style.outlineThickness = 1;
    vis::DrawInstances(bgr, segmentation, annotations, style);

    std::string header = "Latest segmented frame " + std::to_string(result.input.frame);
    if (segmentation.available()) {
        header += "  |  Instances " + std::to_string(segmentation.count());
    }
    return vis::AddHeader(bgr, header);
}

// Nearest-neighbour resize, matching the synchronous mask path.
cv::Mat ToFeatureImageSize(const cv::Mat& image, cv::Size featureImageSize) {
    if (image.size() == featureImageSize) {
        return image;
    }
    cv::Mat resized;
    cv::resize(image, resized, featureImageSize, 0, 0, cv::INTER_NEAREST);
    return resized;
}

bool InsideImage(const cv::KeyPoint& key, const cv::Mat& image, int& x, int& y) {
    if (!std::isfinite(key.pt.x) || !std::isfinite(key.pt.y)) {
        return false;
    }
    x = cvRound(key.pt.x);
    y = cvRound(key.pt.y);
    return x >= 0 && x < image.cols && y >= 0 && y < image.rows;
}

}  // namespace

const char* SemanticFrameStatusName(SemanticFrameStatus status) {
    switch (status) {
        case SemanticFrameStatus::Segmented: return "segmented";
        case SemanticFrameStatus::InferenceFailed: return "inference_failed";
        case SemanticFrameStatus::DroppedOverload: return "dropped_overload";
    }
    return "unknown";
}

AsyncSemantics::AsyncSemantics(std::unique_ptr<FrameFilter> filter, const std::string& outputDir,
                               bool previewEnabled)
    : filter_(std::move(filter)),
      framesLog_(outputDir + "/semantic_frames.csv"),
      keyframesLog_(outputDir + "/semantic_keyframes.csv"),
      trackingLog_(outputDir + "/semantic_tracking.csv"),
      previewEnabled_(previewEnabled) {
    if (!filter_ || !framesLog_ || !keyframesLog_ || !trackingLog_) {
        throw std::runtime_error("Cannot initialize async semantics and its CSV logs");
    }
    framesLog_ << "frame,slam_timestamp_s,status,keyframe,inference_ms,age_ms,"
                  "delivered_frame,age_frames,tracked,features,instances,"
                  "labelled_features,labelled_map_points\n";
    keyframesLog_ << "map,keyframe,source_frame,slam_timestamp_s,status,inference_ms,age_ms,"
                     "applied_frame,age_frames,points_updated,dynamic_points_updated\n";
    trackingLog_ << "frame,slam_timestamp_s,static_matches,unknown_matches,dynamic_matches,"
                    "dynamic_local_candidates_skipped\n";
    worker_ = std::thread(&AsyncSemantics::run, this);
}

AsyncSemantics::~AsyncSemantics() {
    stop();
}

void AsyncSemantics::submit(SemanticFrameInput input, const cv::Mat& image,
                            cv::Size featureImageSize,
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
        job->generation = generation_;
        pending_.push_back(std::move(job));
        if (pending_.size() > MaxPendingFrames) {
            dropForOverload();
        }
    }
    wake_.notify_one();
}

AsyncSemantics::Job* AsyncSemantics::findJob(unsigned long frame) {
    for (auto& job : pending_) {
        if (job->result.input.frame == frame) {
            return job.get();
        }
    }
    if (inFlight_ && inFlight_->result.input.frame == frame) {
        return inFlight_.get();
    }
    for (auto& job : finished_) {
        if (job->result.input.frame == frame) {
            return job.get();
        }
    }
    return nullptr;
}

void AsyncSemantics::markKeyFrame(unsigned long frame, unsigned long map, unsigned long keyframe) {
    std::lock_guard<std::mutex> lock(mutex_);
    Job* job = findJob(frame);
    if (job) {
        job->retained = true;
        job->keyframe = static_cast<long>(keyframe);
        job->map = map;
    }
}

void AsyncSemantics::retain(unsigned long frame) {
    std::lock_guard<std::mutex> lock(mutex_);
    Job* job = findJob(frame);
    if (job) {
        job->retained = true;
    }
}

void AsyncSemantics::dropForOverload() {
    auto victim = std::find_if(pending_.begin(), pending_.end(),
                               [](const std::unique_ptr<Job>& job) { return !job->retained; });
    if (victim == pending_.end()) {
        victim = pending_.begin();
    }

    std::unique_ptr<Job> job = std::move(*victim);
    pending_.erase(victim);
    job->result.status = SemanticFrameStatus::DroppedOverload;
    job->image.release();
    job->keypoints.clear();
    finished_.push_back(std::move(job));
}

std::vector<SemanticFrameResult> AsyncSemantics::takeResults(unsigned long lastFrame) {
    std::vector<SemanticFrameResult> results;
    std::lock_guard<std::mutex> lock(mutex_);
    auto job = finished_.begin();
    while (job != finished_.end()) {
        if ((*job)->result.input.frame <= lastFrame) {
            results.push_back(std::move((*job)->result));
            job = finished_.erase(job);
        } else {
            ++job;
        }
    }
    std::sort(results.begin(), results.end(),
              [](const SemanticFrameResult& a, const SemanticFrameResult& b) {
                  return a.input.frame < b.input.frame;
              });
    return results;
}

cv::Mat AsyncSemantics::latestPreview() {
    std::lock_guard<std::mutex> lock(mutex_);
    return latestPreview_;
}

void AsyncSemantics::reportFrame(const SemanticFrameResult& result, const char* status,
                                 long deliveredFrame, const FrameSummary& summary) {
    std::lock_guard<std::mutex> lock(mutex_);
    writeFrameRow(result, status, deliveredFrame, summary);
}

void AsyncSemantics::reportKeyFrame(const SemanticFrameResult& result, unsigned long map,
                                    unsigned long keyframe, const char* status,
                                    long appliedFrame, int updated, int dynamic) {
    std::lock_guard<std::mutex> lock(mutex_);
    writeKeyFrameRow(result, map, keyframe, status, appliedFrame, updated, dynamic);
}

void AsyncSemantics::reportTracking(unsigned long frame, double timestamp, int staticPoints,
                                    int unknownPoints, int dynamicPoints, int dynamicCandidates) {
    std::lock_guard<std::mutex> lock(mutex_);
    trackingLog_ << frame << ',' << std::setprecision(17) << timestamp << ','
                 << staticPoints << ',' << unknownPoints << ',' << dynamicPoints << ','
                 << dynamicCandidates << '\n';
}

void AsyncSemantics::writeFrameRow(const SemanticFrameResult& result, const char* status,
                                   long deliveredFrame, const FrameSummary& summary) {
    const double age =
        std::chrono::duration<double, std::milli>(Clock::now() - result.submitted).count();
    const auto& input = result.input;
    const long ageFrames =
        deliveredFrame < 0 ? -1 : deliveredFrame - static_cast<long>(input.frame);
    framesLog_ << input.frame << ',' << std::setprecision(17) << input.timestamp << ','
               << status << ',' << summary.keyframe << ',' << result.inferenceMs << ','
               << age << ',' << deliveredFrame << ',' << ageFrames << ','
               << (summary.tracked ? 1 : 0) << ',' << summary.features << ','
               << summary.instances << ',' << summary.labelledFeatures << ','
               << summary.labelledMapPoints << '\n';
}

void AsyncSemantics::writeKeyFrameRow(const SemanticFrameResult& result, unsigned long map,
                                      unsigned long keyframe, const char* status,
                                      long appliedFrame, int updated, int dynamic) {
    const double age =
        std::chrono::duration<double, std::milli>(Clock::now() - result.submitted).count();
    const auto& input = result.input;
    const long ageFrames =
        appliedFrame < 0 ? -1 : appliedFrame - static_cast<long>(input.frame);
    keyframesLog_ << map << ',' << keyframe << ',' << input.frame << ','
                  << std::setprecision(17) << input.timestamp << ',' << status << ','
                  << result.inferenceMs << ',' << age << ',' << appliedFrame << ','
                  << ageFrames << ',' << updated << ',' << dynamic << '\n';
}

// Logs a job that Tracking will never receive. Caller holds mutex_.
void AsyncSemantics::discard(Job& job, const char* status) {
    FrameSummary summary;
    summary.keyframe = job.keyframe;
    writeFrameRow(job.result, status, -1, summary);
    if (job.keyframe >= 0) {
        writeKeyFrameRow(job.result, job.map, static_cast<unsigned long>(job.keyframe),
                         status, -1, 0, 0);
    }
}

void AsyncSemantics::invalidate() {
    std::lock_guard<std::mutex> lock(mutex_);
    ++generation_;
    latestPreview_.release();
    for (auto& job : pending_) {
        discard(*job, "map_changed");
    }
    pending_.clear();
    for (auto& job : finished_) {
        discard(*job, "map_changed");
    }
    finished_.clear();
    // An in-flight job is discarded by the worker when it finishes, because
    // its generation no longer matches.
}

void AsyncSemantics::stop() {
    std::lock_guard<std::mutex> stopLock(stopMutex_);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stopping_) {
            return;
        }
        stopping_ = true;
        for (auto& job : pending_) {
            discard(*job, "shutdown");
        }
        pending_.clear();
        for (auto& job : finished_) {
            discard(*job, "shutdown");
        }
        finished_.clear();
    }
    wake_.notify_one();
    worker_.join();
    std::lock_guard<std::mutex> lock(mutex_);
    framesLog_.flush();
    keyframesLog_.flush();
    trackingLog_.flush();
}

// Runs inference and samples both label images at the submitted keypoints.
// Sets the status to Segmented or InferenceFailed.
void AsyncSemantics::segment(Job& job, cv::Mat& originalMask) {
    auto& result = job.result;
    result.status = SemanticFrameStatus::InferenceFailed;

    FilterResult output = filter_->process({job.image, {}, 0});
    ValidateMask(output.exclusionMask, job.image.size());
    if (output.exclusionMask.empty()) {
        return;
    }
    if (previewEnabled_) {
        originalMask = output.exclusionMask;
    }

    const cv::Mat mask = ToFeatureImageSize(output.exclusionMask, job.featureImageSize);
    result.observations.reserve(job.keypoints.size());
    for (const auto& key : job.keypoints) {
        int x = 0;
        int y = 0;
        if (!InsideImage(key, mask, x, y)) {
            result.observations.push_back(SemanticObservation::Unobserved);
        } else if (mask.at<unsigned char>(y, x)) {
            result.observations.push_back(SemanticObservation::Masked);
        } else {
            result.observations.push_back(SemanticObservation::Background);
        }
    }

    if (output.instances.available()) {
        const cv::Mat labels = ToFeatureImageSize(output.instances.labels, job.featureImageSize);
        result.keypointInstances.reserve(job.keypoints.size());
        for (const auto& key : job.keypoints) {
            int x = 0;
            int y = 0;
            if (InsideImage(key, labels, x, y)) {
                result.keypointInstances.push_back(labels.at<int>(y, x));
            } else {
                result.keypointInstances.push_back(-1);
            }
        }
        result.segmentation = std::move(output.instances);
    }

    result.status = SemanticFrameStatus::Segmented;
}

void AsyncSemantics::run() {
    for (;;) {
        {
            std::unique_lock<std::mutex> lock(mutex_);
            wake_.wait(lock, [this] { return stopping_ || !pending_.empty(); });
            if (stopping_) {
                return;
            }
            inFlight_ = std::move(pending_.front());
            pending_.pop_front();
        }

        // inFlight_ is only reassigned by this thread, so it can be used
        // without the lock. Other threads touch only its protection fields.
        Job& job = *inFlight_;
        auto& result = job.result;
        const auto start = Clock::now();
        cv::Mat originalMask;
        try {
            segment(job, originalMask);
        } catch (const std::exception& error) {
            result.status = SemanticFrameStatus::InferenceFailed;
            std::cerr << "Semantic inference failed on frame " << result.input.frame
                      << ": " << error.what() << '\n';
        }
        result.inferenceMs = std::chrono::duration<double, std::milli>(Clock::now() - start).count();

        cv::Mat preview;
        if (result.status == SemanticFrameStatus::Segmented && !originalMask.empty()) {
            try {
                preview = RenderFramePreview(job.image, originalMask, result);
            } catch (const cv::Exception& error) {
                std::cerr << "Could not render frame " << result.input.frame
                          << ": " << error.what() << '\n';
            }
        }
        // Hand the submitted image on with a segmented result; the job's own
        // reference is released either way.
        if (result.status == SemanticFrameStatus::Segmented) {
            result.image = job.image;
        }
        job.image.release();
        job.keypoints.clear();

        std::lock_guard<std::mutex> lock(mutex_);
        std::unique_ptr<Job> finished = std::move(inFlight_);
        if (stopping_) {
            discard(*finished, "shutdown");
        } else if (generation_ != finished->generation) {
            discard(*finished, "map_changed");
        } else {
            if (!preview.empty()) {
                latestPreview_ = std::move(preview);
            }
            finished_.push_back(std::move(finished));
        }
    }
}

}  // namespace project_filtering
