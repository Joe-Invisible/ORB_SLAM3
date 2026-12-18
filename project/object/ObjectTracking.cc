#include "project/object/ObjectTracking.h"
#include "project/visualisation/InstanceOverlay.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace project_object {

namespace {

// Outcome of processing one queued observation.
enum class FrameStatus { Tracked, NoSegmentation, Failed };

// Name used for the status in object_frames.csv.
const char* FrameStatusName(FrameStatus status) {
    switch (status) {
        case FrameStatus::Tracked:
            return "tracked";
        case FrameStatus::NoSegmentation:
            return "no_segmentation";
        case FrameStatus::Failed:
            return "failed";
    }
    return "unknown";
}

double MillisecondsBetween(std::chrono::steady_clock::time_point start,
                           std::chrono::steady_clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

// Timestamps need more digits than the other columns: dataset timestamps can
// be ~1e9 seconds. The stream precision is restored afterwards.
void WriteTimestamp(std::ostream& stream, double timestamp) {
    const std::streamsize previous = stream.precision();
    stream << std::setprecision(17) << timestamp << std::setprecision(previous);
}

// Writes ",x,y,z" for a vector, or ",,," when it is not available.
void WriteVector(std::ostream& stream, const Eigen::Vector3d& vector, bool available) {
    for (int i = 0; i < 3; ++i) {
        stream << ',';
        if (available) {
            stream << vector(i);
        }
    }
}

}  // namespace

ObjectTracking::ObjectTracking(ObjectTrackManager manager, const std::string& outputDir,
                               const ObjectTrackingOptions& options) :
    manager_(std::move(manager)),
    framesLog_(outputDir + "/object_frames.csv"),
    tracksLog_(outputDir + "/object_tracks.csv"),
    options_(options) {
    if (options_.maxQueuedFrames == 0) {
        throw std::invalid_argument("ObjectTracking: maxQueuedFrames must be at least 1");
    }
    if (!framesLog_ || !tracksLog_) {
        throw std::runtime_error("ObjectTracking: cannot open object tracking logs in " +
                                 outputDir);
    }

    framesLog_ << "sequence,frame,slam_timestamp_s,map,status,instances,matched,created,"
                  "live_tracks,queue_ms,update_ms\n";
    tracksLog_ << "sequence,frame,slam_timestamp_s,track,label,class_id,detection_score,"
                  "box_x,box_y,box_w,box_h,created,match_score,hits,features,map_points,"
                  "measured,centre_x,centre_y,centre_z,depth_inliers,truncated_h,truncated_v,"
                  "state_updated,nis,existence,colour_distance\n";

    if (manager_.hasStateModel()) {
        statesLog_.open(outputDir + "/object_states.csv");
        if (!statesLog_) {
            throw std::runtime_error("ObjectTracking: cannot open object_states.csv in " +
                                     outputDir);
        }
        statesLog_ << "sequence,frame,slam_timestamp_s,track,class_id,label,created,hits,"
                      "misses,existence,visibility,in_view,occluded,detection_probability,"
                      "state_map,position_x,position_y,position_z,velocity_x,velocity_y,"
                      "velocity_z,position_sigma,velocity_chi2,extent_1,extent_2,extent_3\n";
    }

    worker_ = std::thread(&ObjectTracking::run, this);
}

ObjectTracking::~ObjectTracking() {
    stop();
}

void ObjectTracking::consume(ObjectFrameObservation&& observation) {
    std::unique_ptr<Job> job(new Job());
    job->observation = std::move(observation);
    job->queued = Clock::now();

    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stopping_) {
            return;
        }

        statistics_.received += 1;
        queue_.push_back(std::move(job));

        // Drop the oldest waiting observations beyond the limit. The worker
        // logs them, so file writes stay off the tracking thread.
        while (queue_.size() > options_.maxQueuedFrames) {
            const ObjectFrameObservation& oldest = queue_.front()->observation;

            DroppedFrame dropped;
            dropped.frame = oldest.frame;
            dropped.timestamp = oldest.timestamp;
            dropped.map = oldest.map;
            dropped_.push_back(dropped);

            queue_.pop_front();
            statistics_.dropped += 1;
        }
    }
    wake_.notify_one();
}

void ObjectTracking::stop() {
    std::lock_guard<std::mutex> stopLock(stopMutex_);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stopping_) {
            return;
        }
        stopping_ = true;
    }
    wake_.notify_one();

    // The worker drains the queue before it exits.
    worker_.join();

    framesLog_.flush();
    tracksLog_.flush();
    if (statesLog_.is_open()) {
        statesLog_.flush();
    }
}

ObjectTracking::Statistics ObjectTracking::statistics() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return statistics_;
}

cv::Mat ObjectTracking::latestPreview() {
    std::lock_guard<std::mutex> lock(mutex_);
    return latestPreview_;
}

void ObjectTracking::run() {
    while (true) {
        std::unique_ptr<Job> job;
        std::vector<DroppedFrame> dropped;
        bool stopping = false;

        {
            std::unique_lock<std::mutex> lock(mutex_);
            wake_.wait(lock, [this]() {
                return stopping_ || !queue_.empty() || !dropped_.empty();
            });

            dropped.swap(dropped_);
            if (!queue_.empty()) {
                job = std::move(queue_.front());
                queue_.pop_front();
            }
            stopping = stopping_;
        }

        // Dropped frames are older than anything still queued, so logging
        // them first keeps the frame log in arrival order.
        for (const DroppedFrame& frame : dropped) {
            startSequenceIfRenumbered(frame.frame);
            writeDroppedRow(frame);
        }

        if (job) {
            process(*job);
            continue;
        }

        if (stopping) {
            return;
        }
    }
}

void ObjectTracking::process(const Job& job) {
    const ObjectFrameObservation& observation = job.observation;
    startSequenceIfRenumbered(observation.frame);

    const Clock::time_point start = Clock::now();
    const double queueMs = MillisecondsBetween(job.queued, start);

    std::vector<TrackAssignment> assignments;
    FrameStatus status = FrameStatus::Tracked;

    try {
        assignments = manager_.update(observation);
        if (!observation.segmentation.available()) {
            status = FrameStatus::NoSegmentation;
        }
    } catch (const std::exception& error) {
        // The manager applies nothing from a frame it throws on, so
        // tracking can continue with the next observation.
        std::cerr << "Object tracking failed on frame " << observation.frame << ": "
                  << error.what() << '\n';
        status = FrameStatus::Failed;
    }

    const double updateMs = MillisecondsBetween(start, Clock::now());

    writeFrameRow(observation, FrameStatusName(status), assignments, queueMs, updateMs);
    writeTrackRows(observation, assignments);
    if (manager_.hasStateModel() && status == FrameStatus::Tracked) {
        writeStateRows(observation, assignments);
    }

    if (options_.renderPreview && status == FrameStatus::Tracked) {
        renderPreview(observation, assignments);
    }

    std::lock_guard<std::mutex> lock(mutex_);
    switch (status) {
        case FrameStatus::Tracked:
            statistics_.tracked += 1;
            break;
        case FrameStatus::NoSegmentation:
            statistics_.noSegmentation += 1;
            break;
        case FrameStatus::Failed:
            statistics_.failed += 1;
            break;
    }
}

void ObjectTracking::startSequenceIfRenumbered(unsigned long frame) {
    if (!haveFrame_) {
        haveFrame_ = true;
        lastFrame_ = frame;

        std::lock_guard<std::mutex> lock(mutex_);
        statistics_.sequences = 1;
        return;
    }

    if (frame > lastFrame_) {
        lastFrame_ = frame;
        return;
    }

    // Frame IDs restarted: the old tracks refer to a previous run of SLAM.
    manager_.reset();
    sequence_ += 1;
    lastFrame_ = frame;

    std::lock_guard<std::mutex> lock(mutex_);
    statistics_.sequences += 1;
}

void ObjectTracking::writeFrameRow(const ObjectFrameObservation& observation,
                                   const char* status,
                                   const std::vector<TrackAssignment>& assignments,
                                   double queueMs, double updateMs) {
    int matched = 0;
    int created = 0;
    for (const TrackAssignment& assignment : assignments) {
        if (assignment.created) {
            created += 1;
        } else if (assignment.track >= 0) {
            matched += 1;
        }
    }

    framesLog_ << sequence_ << ',' << observation.frame << ',';
    WriteTimestamp(framesLog_, observation.timestamp);
    framesLog_ << ',' << observation.map << ',' << status << ','
               << observation.segmentation.count() << ',' << matched << ',' << created << ','
               << manager_.tracks().size() << ',' << queueMs << ',' << updateMs << '\n';
}

void ObjectTracking::writeDroppedRow(const DroppedFrame& dropped) {
    framesLog_ << sequence_ << ',' << dropped.frame << ',';
    WriteTimestamp(framesLog_, dropped.timestamp);
    framesLog_ << ',' << dropped.map << ",dropped_overload,-1,-1,-1,-1,-1,-1\n";
}

void ObjectTracking::writeTrackRows(const ObjectFrameObservation& observation,
                                    const std::vector<TrackAssignment>& assignments) {
    // assignments[0] is the background placeholder.
    for (std::size_t label = 1; label < assignments.size(); ++label) {
        const project_filtering::Instance& instance = observation.segmentation.instances[label];
        if (!instance.isValid()) {
            continue;
        }

        const TrackAssignment& assignment = assignments[label];
        const ObjectTrack* track = findTrack(assignment.track);

        // A matched or created track's last observation is this instance;
        // an instance without a track is observed here only for the log.
        const ObjectInstanceObservation unassigned =
            track ? ObjectInstanceObservation()
                  : ObserveInstance(observation, static_cast<int>(label));
        const ObjectInstanceObservation& observed = track ? track->last : unassigned;

        const std::vector<ObjectFeature>& features = observed.features;
        const long mapPoints = std::count_if(features.begin(), features.end(),
                                             [](const ObjectFeature& feature) {
                                                 return feature.hasMapPoint();
                                             });
        const ObjectMeasurement& measurement = observed.measurement;

        tracksLog_ << sequence_ << ',' << observation.frame << ',';
        WriteTimestamp(tracksLog_, observation.timestamp);
        tracksLog_ << ',' << (track ? track->id : -1) << ',' << label << ','
                   << instance.classId << ',' << instance.score << ','
                   << instance.box.x << ',' << instance.box.y << ','
                   << instance.box.width << ',' << instance.box.height << ','
                   << (assignment.created ? 1 : 0) << ',' << assignment.score << ','
                   << (track ? track->hits : 0) << ',' << features.size() << ','
                   << mapPoints << ',' << (measurement.valid ? 1 : 0);
        WriteVector(tracksLog_, measurement.centre, measurement.valid);
        tracksLog_ << ',' << measurement.inliers
                   << ',' << (measurement.truncatedHorizontally ? 1 : 0)
                   << ',' << (measurement.truncatedVertically ? 1 : 0)
                   << ',' << (assignment.stateUpdated ? 1 : 0) << ',' << assignment.nis
                   << ',' << (track ? track->existence : 0.0)
                   << ',' << assignment.colourDistance << '\n';
    }
}

void ObjectTracking::writeStateRows(const ObjectFrameObservation& observation,
                                    const std::vector<TrackAssignment>& assignments) {
    for (const ObjectTrack& track : manager_.tracks()) {
        int label = -1;
        bool created = false;
        for (std::size_t i = 1; i < assignments.size(); ++i) {
            if (assignments[i].track == track.id) {
                label = static_cast<int>(i);
                created = assignments[i].created;
            }
        }

        const ObjectPrediction& prediction = track.prediction;
        const ObjectState& state = track.state;

        statesLog_ << sequence_ << ',' << observation.frame << ',';
        WriteTimestamp(statesLog_, observation.timestamp);
        statesLog_ << ',' << track.id << ',' << track.classId << ',' << label << ','
                   << (created ? 1 : 0) << ',' << track.hits << ',' << track.misses << ','
                   << track.existence << ','
                   << ObjectVisibilityName(prediction.visibility) << ','
                   << prediction.inView << ',' << prediction.occluded << ','
                   << prediction.detectionProbability << ',';

        if (!state.initialised) {
            statesLog_ << ",,,,,,,,,,,\n";
            continue;
        }

        const Eigen::Vector3d axes = ExtentAxes(state);
        statesLog_ << state.map;
        WriteVector(statesLog_, state.position(), true);
        WriteVector(statesLog_, state.velocity(), true);
        statesLog_ << ',' << PositionSigma(state) << ',' << VelocityChiSquare(state);
        WriteVector(statesLog_, axes, true);
        statesLog_ << '\n';
    }
}

void ObjectTracking::renderPreview(const ObjectFrameObservation& observation,
                                   const std::vector<TrackAssignment>& assignments) {
    namespace vis = project_visualisation;

    if (observation.image.empty()) {
        return;
    }

    int created = 0;
    std::vector<vis::InstanceAnnotation> annotations;
    for (std::size_t label = 1; label < assignments.size(); ++label) {
        const TrackAssignment& assignment = assignments[label];
        if (assignment.track < 0) {
            continue;
        }

        const int classId = observation.segmentation.instances[label].classId;
        std::string text = "ID " + std::to_string(assignment.track) + " " + vis::ClassName(classId);
        if (assignment.created) {
            text += " (new)";
            created += 1;
        }

        vis::InstanceAnnotation annotation;
        annotation.label = static_cast<int>(label);
        annotation.color = vis::PaletteColor(assignment.track);
        annotation.text = text;
        annotations.push_back(annotation);
    }

    vis::OverlayStyle style;
    style.fillOpacity = 0.35;

    cv::Mat preview;
    try {
        cv::Mat bgr = vis::ToBgr(observation.image);
        vis::DrawInstances(bgr, observation.segmentation, annotations, style);
        drawUnmatchedPredictions(bgr, assignments);

        std::ostringstream header;
        header << "Object tracks (" << manager_.matcher().name() << ")  |  frame "
               << observation.frame << "  |  visible " << annotations.size()
               << "  |  new " << created << "  |  live " << manager_.tracks().size();
        preview = vis::AddHeader(bgr, header.str());
    } catch (const std::exception& error) {
        // cv::Exception, or std::invalid_argument for an image whose size
        // does not match the labels. The preview is optional, so tracking
        // continues.
        std::cerr << "Could not render object tracks of frame " << observation.frame << ": "
                  << error.what() << '\n';
        return;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    latestPreview_ = std::move(preview);
}

// Outlines the predicted box of every live track that found no instance in
// this frame but is predicted inside the image, e.g. while occluded.
void ObjectTracking::drawUnmatchedPredictions(cv::Mat& image,
                                              const std::vector<TrackAssignment>& assignments) const {
    for (const ObjectTrack& track : manager_.tracks()) {
        const bool matched = std::any_of(assignments.begin(), assignments.end(),
                                         [&track](const TrackAssignment& assignment) {
                                             return assignment.track == track.id;
                                         });
        const ObjectPrediction& prediction = track.prediction;
        if (matched || !prediction.available ||
            prediction.visibility == ObjectVisibility::OutOfView) {
            continue;
        }

        const cv::Rect box = cv::Rect(prediction.box) & cv::Rect(0, 0, image.cols, image.rows);
        if (box.area() <= 0) {
            continue;
        }

        const cv::Scalar color = project_visualisation::PaletteColor(track.id);
        cv::rectangle(image, box, color, 1, cv::LINE_AA);

        const std::string text = "ID " + std::to_string(track.id) + " " +
                                 ObjectVisibilityName(prediction.visibility);
        const cv::Point origin(box.x + 2, std::max(box.y + 12, 12));
        cv::putText(image, text, origin, cv::FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv::LINE_AA);
    }
}

// Tracks are ordered by ID. Every track assigned in the latest update is
// still alive, because only unmatched tracks are deleted.
const ObjectTrack* ObjectTracking::findTrack(int id) const {
    const ObjectTrackList& tracks = manager_.tracks();

    auto found = std::lower_bound(tracks.begin(), tracks.end(), id,
                                  [](const ObjectTrack& track, int wanted) {
                                      return track.id < wanted;
                                  });
    if (found == tracks.end() || found->id != id) {
        return nullptr;
    }
    return &*found;
}

}  // namespace project_object
