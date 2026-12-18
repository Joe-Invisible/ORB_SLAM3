#include "project/object/BoxIoUMatcher.h"
#include "project/object/ObjectTrackManager.h"

#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using project_filtering::InstanceSegmentation;
using project_object::BoxIoUMatcher;
using project_object::ObjectFeature;
using project_object::ObjectFrameObservation;
using project_object::ObjectMatcher;
using project_object::ObjectTrack;
using project_object::ObjectTrackList;
using project_object::ObjectTrackManager;
using project_object::TrackAssignment;
using project_object::TrackMatch;

namespace {

constexpr int Person = 0;
constexpr int Chair = 56;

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

template <typename Exception, typename Operation>
void RequireThrows(Operation operation, const std::string& message) {
    bool thrown = false;
    try {
        operation();
    } catch (const Exception&) {
        thrown = true;
    }
    Require(thrown, message);
}

struct Detection {
    int left;
    int classId;
};

// A 20x20 box whose top-left corner is (left, 10). Two boxes shifted by
// 2 columns have IoU 18/22 = 0.82; by 10 columns, 10/30 = 0.33.
cv::Rect BoxAt(int left) {
    return cv::Rect(left, 10, 20, 20);
}

// Observation of one segmented frame. Instance labels follow the order of
// detections, starting at 1. Later detections overwrite earlier ones where
// boxes overlap, as in the label image of a real segmentation.
ObjectFrameObservation Frame(unsigned long frame, const std::vector<Detection>& detections) {
    ObjectFrameObservation observation;
    observation.frame = frame;
    observation.timestamp = 0.1 * static_cast<double>(frame);
    observation.segmentation = InstanceSegmentation(ImageSize);

    const cv::Mat full(20, 20, CV_8UC1, cv::Scalar(255));
    for (const Detection& detection : detections) {
        observation.segmentation.setNextInstanceLabel(BoxAt(detection.left), full,
                                                      detection.classId, 0.9f);
    }
    return observation;
}

// A frame that was segmented and contained no objects.
ObjectFrameObservation NothingFound(unsigned long frame) {
    return Frame(frame, {});
}

// A frame whose segmentation is missing.
ObjectFrameObservation NotSegmented(unsigned long frame) {
    ObjectFrameObservation observation;
    observation.frame = frame;
    return observation;
}

ObjectTrackManager BoxIoUManager() {
    return ObjectTrackManager(std::unique_ptr<ObjectMatcher>(new BoxIoUMatcher()));
}

const ObjectTrack& OnlyTrack(const ObjectTrackManager& manager) {
    RequireEqual(manager.tracks().size(), 1, "Number of live tracks");
    return manager.tracks()[0];
}

// Returns whatever matches the test sets, and records what it was given.
// Lets the tests drive the manager independently of any real matcher.
class ScriptedMatcher : public ObjectMatcher {
public:
    std::vector<TrackMatch> next;
    std::size_t tracksSeen = 0;
    const uchar* imageSeen = nullptr;

    std::string name() const override { return "scripted"; }

    std::vector<TrackMatch> match(const ObjectTrackList& tracks,
                                  const ObjectFrameObservation& frame,
                                  const project_object::ObjectMeasurementList&) override {
        tracksSeen = tracks.size();
        imageSeen = frame.image.data;
        return next;
    }
};

TrackMatch Pair(int track, int instance) {
    TrackMatch match;
    match.track = track;
    match.instance = instance;
    match.score = 0.5f;
    return match;
}

// ---------------------------------------------------------------------------
// Track lifecycle, using the box IoU matcher.

void TestFirstFrameCreatesTracks() {
    ObjectTrackManager manager = BoxIoUManager();
    const std::vector<TrackAssignment> assignments =
        manager.update(Frame(1, {{10, Person}, {100, Chair}}));

    RequireEqual(assignments.size(), 3, "One assignment per instance label");
    RequireEqual(assignments[0].track, -1, "Background placeholder");
    RequireEqual(assignments[1].track, 1, "First instance gets ID 1");
    RequireEqual(assignments[2].track, 2, "Second instance gets ID 2");
    Require(assignments[1].created && assignments[2].created, "New tracks are marked created");

    RequireEqual(manager.tracks().size(), 2, "Number of live tracks");
    RequireEqual(manager.tracks()[1].classId, Chair, "Track class");
    RequireEqual(manager.tracks()[1].hits, 1, "Hits of a new track");
}

void TestTrackFollowsMovingObject() {
    ObjectTrackManager manager = BoxIoUManager();

    for (unsigned long frame = 1; frame <= 5; ++frame) {
        const int left = 10 + 2 * static_cast<int>(frame);
        const std::vector<TrackAssignment> assignments =
            manager.update(Frame(frame, {{left, Person}}));

        RequireEqual(assignments[1].track, 1, "Moving object keeps its ID");
        Require(assignments[1].created == (frame == 1), "Only the first frame creates the track");
        Require(frame == 1 || assignments[1].score > 0.8f, "Continued track reports the IoU");
    }

    const ObjectTrack& track = OnlyTrack(manager);
    RequireEqual(track.hits, 5, "Hits");
    RequireEqual(track.firstFrame, 1, "First frame");
    RequireEqual(track.last.frame, 5, "Last matched frame");
    Require(track.last.instance.box == BoxAt(20), "Track box is the latest detection");
}

// Instance labels are local to each frame; the track ID follows the box.
void TestIdentityFollowsBoxNotLabel() {
    ObjectTrackManager manager = BoxIoUManager();
    manager.update(Frame(1, {{10, Person}, {100, Person}}));

    const std::vector<TrackAssignment> assignments =
        manager.update(Frame(2, {{102, Person}, {12, Person}}));

    RequireEqual(assignments[1].track, 2, "Right-hand object, now label 1");
    RequireEqual(assignments[2].track, 1, "Left-hand object, now label 2");
}

void TestShortMissKeepsTrack() {
    ObjectTrackManager manager = BoxIoUManager();
    manager.update(Frame(1, {{10, Person}}));
    manager.update(NothingFound(2));
    manager.update(NothingFound(3));

    RequireEqual(OnlyTrack(manager).misses, 2, "Misses after two empty frames");

    const std::vector<TrackAssignment> assignments = manager.update(Frame(4, {{12, Person}}));

    RequireEqual(assignments[1].track, 1, "Object keeps its ID across a short miss");
    Require(!assignments[1].created, "Track is continued, not created");
    RequireEqual(OnlyTrack(manager).misses, 0, "Misses reset by a match");
    RequireEqual(OnlyTrack(manager).hits, 2, "Hits");
}

void TestLongMissDeletesTrack() {
    ObjectTrackManager manager = BoxIoUManager();
    manager.update(Frame(1, {{10, Person}}));
    manager.update(NothingFound(2));
    manager.update(NothingFound(3));
    manager.update(NothingFound(4));

    Require(manager.tracks().empty(), "Track is deleted after more than maxMisses misses");

    const std::vector<TrackAssignment> assignments = manager.update(Frame(5, {{10, Person}}));
    RequireEqual(assignments[1].track, 2, "A reappearing object gets a new ID");
    Require(assignments[1].created, "Reappearance creates a track");
}

// Frames that were never segmented still count towards the frame gap.
void TestFrameGap() {
    ObjectTrackManager manager = BoxIoUManager();
    manager.update(Frame(1, {{10, Person}}));

    std::vector<TrackAssignment> assignments = manager.update(Frame(11, {{10, Person}}));
    RequireEqual(assignments[1].track, 1, "A gap of exactly maxFrameGap keeps the track");

    assignments = manager.update(Frame(22, {{10, Person}}));
    RequireEqual(assignments[1].track, 2, "A gap above maxFrameGap starts a new track");
    RequireEqual(OnlyTrack(manager).id, 2, "The stale track was deleted");
}

void TestUnavailableSegmentation() {
    ObjectTrackManager manager = BoxIoUManager();
    manager.update(Frame(1, {{10, Person}}));

    const std::vector<TrackAssignment> assignments = manager.update(NotSegmented(2));
    Require(assignments.empty(), "An unsegmented frame returns no assignments");
    RequireEqual(OnlyTrack(manager).misses, 0, "An unsegmented frame is not a miss");

    manager.update(Frame(3, {{12, Person}}));
    RequireEqual(OnlyTrack(manager).id, 1, "Track continues after an unsegmented frame");
    RequireEqual(OnlyTrack(manager).hits, 2, "Hits");
}

void TestClassChangeStartsNewTrack() {
    ObjectTrackManager manager = BoxIoUManager();
    manager.update(Frame(1, {{10, Person}}));

    const std::vector<TrackAssignment> assignments = manager.update(Frame(2, {{10, Chair}}));

    RequireEqual(assignments[1].track, 2, "Same box with another class is a new object");
    RequireEqual(manager.tracks().size(), 2, "The person track survives its first miss");
    RequireEqual(manager.tracks()[0].misses, 1, "The person track missed once");
}

void TestIdsAreNotReused() {
    ObjectTrackManager manager = BoxIoUManager();
    manager.update(Frame(5, {{10, Person}, {100, Chair}}));
    manager.reset();

    Require(manager.tracks().empty(), "reset() deletes all tracks");

    // reset() also forgets the frame order, so numbering may restart.
    const std::vector<TrackAssignment> assignments =
        manager.update(Frame(1, {{10, Person}, {100, Chair}}));
    RequireEqual(assignments[1].track, 3, "IDs continue after reset");
    RequireEqual(assignments[2].track, 4, "IDs continue after reset");
}

void TestFrameOrder() {
    ObjectTrackManager manager = BoxIoUManager();
    manager.update(Frame(5, {{10, Person}}));
    manager.update(NotSegmented(6));

    for (unsigned long frame : {4UL, 5UL, 6UL}) {
        RequireThrows<std::invalid_argument>(
            [&]() { manager.update(Frame(frame, {{10, Person}})); },
            "Frame " + std::to_string(frame) + " out of order must be rejected");
    }

    RequireEqual(OnlyTrack(manager).hits, 1, "Rejected updates do not change tracks");
}

// ---------------------------------------------------------------------------
// What a track remembers about its last instance.

void TestLastObservationRecordsInstance() {
    // The chair overlaps the person's right half and claims those pixels.
    ObjectFrameObservation frame = Frame(3, {{10, Person}, {20, Chair}});
    frame.image = cv::Mat(ImageSize, CV_8UC3, cv::Scalar(1, 2, 3));
    frame.hasPose = true;
    frame.Tcw = Sophus::SE3f(Sophus::SO3f(), Eigen::Vector3f(1.0f, 2.0f, 3.0f));

    // Features: two on the person, one on the chair, one on the background,
    // one that could not be sampled.
    const int featureLabels[] = {1, 2, 1, 0, -1};
    for (int i = 0; i < 5; ++i) {
        ObjectFeature feature;
        feature.instance = featureLabels[i];
        feature.mapPoint = 100 + i;
        frame.features.push_back(feature);
    }

    ObjectTrackManager manager = BoxIoUManager();
    manager.update(frame);

    const ObjectTrack& person = manager.tracks()[0];
    RequireEqual(person.last.frame, 3, "Observation frame");
    RequireEqual(person.last.label, 1, "Observation label");
    Require(person.last.image.data == frame.image.data, "Frame image shared, not copied");
    Require(person.last.hasPose, "Pose flag copied");
    Require(person.last.Tcw.translation().isApprox(Eigen::Vector3f(1.0f, 2.0f, 3.0f)),
            "Pose copied");

    RequireEqual(person.last.features.size(), 2, "Only the person's features are kept");
    RequireEqual(person.last.features[0].mapPoint, 100, "First person feature, in order");
    RequireEqual(person.last.features[1].mapPoint, 102, "Second person feature, in order");

    Require(person.last.mask.size() == BoxAt(10).size(), "Mask covers the box");
    RequireEqual(cv::countNonZero(person.last.mask), 10 * 20, "Person keeps its left half");

    const ObjectTrack& chair = manager.tracks()[1];
    RequireEqual(chair.last.features.size(), 1, "Chair features");
    RequireEqual(cv::countNonZero(chair.last.mask), 20 * 20, "Chair keeps its whole box");
}

// ---------------------------------------------------------------------------
// The manager relies on the matcher only through the ObjectMatcher interface.

void TestNullMatcherRejected() {
    RequireThrows<std::invalid_argument>(
        []() { ObjectTrackManager manager(nullptr); },
        "A null matcher must be rejected");
}

// The manager continues whichever track the matcher names, even with no
// box overlap at all.
void TestManagerFollowsMatcher() {
    ScriptedMatcher* matcher = new ScriptedMatcher();
    ObjectTrackManager manager{std::unique_ptr<ObjectMatcher>(matcher)};

    manager.update(Frame(1, {{10, Person}}));
    RequireEqual(matcher->tracksSeen, 0, "No tracks exist before the first frame");

    matcher->next = {Pair(0, 2)};
    ObjectFrameObservation frame = Frame(2, {{150, Chair}, {100, Person}});
    frame.image = cv::Mat(ImageSize, CV_8UC1, cv::Scalar(7));
    const std::vector<TrackAssignment> assignments = manager.update(frame);

    RequireEqual(matcher->tracksSeen, 1, "The matcher sees the live track");
    Require(matcher->imageSeen == frame.image.data, "The matcher receives the frame image");
    RequireEqual(assignments[2].track, 1, "Matched instance continues track 1");
    Require(!assignments[2].created, "Matched instance is not a new track");
    RequireEqual(assignments[1].track, 2, "Unmatched instance starts track 2");
    Require(manager.tracks()[0].last.instance.box == BoxAt(100), "Track takes the new box");
}

void TestBrokenMatcherRejected() {
    ScriptedMatcher* matcher = new ScriptedMatcher();
    ObjectTrackManager manager{std::unique_ptr<ObjectMatcher>(matcher)};
    manager.update(Frame(1, {{10, Person}, {100, Person}}));

    const std::vector<std::vector<TrackMatch>> broken = {
        {Pair(2, 1)},               // track index out of range
        {Pair(-1, 1)},              // negative track index
        {Pair(0, 0)},               // background placeholder
        {Pair(0, 3)},               // label beyond the instances
        {Pair(0, 1), Pair(0, 2)},   // same track twice
        {Pair(0, 1), Pair(1, 1)},   // same instance twice
    };

    unsigned long frame = 2;
    for (const std::vector<TrackMatch>& matches : broken) {
        matcher->next = matches;
        RequireThrows<std::logic_error>(
            [&]() { manager.update(Frame(frame, {{12, Person}, {102, Person}})); },
            "Broken matcher output must be rejected at frame " + std::to_string(frame));

        RequireEqual(manager.tracks().size(), 2, "Tracks unchanged after rejection");
        RequireEqual(manager.tracks()[0].hits, 1, "Tracks unchanged after rejection");
        RequireEqual(manager.tracks()[0].misses, 0, "Tracks unchanged after rejection");

        frame += 1;
    }
}

}  // namespace

int main() {
    try {
        TestFirstFrameCreatesTracks();
        TestTrackFollowsMovingObject();
        TestIdentityFollowsBoxNotLabel();
        TestShortMissKeepsTrack();
        TestLongMissDeletesTrack();
        TestFrameGap();
        TestUnavailableSegmentation();
        TestClassChangeStartsNewTrack();
        TestIdsAreNotReused();
        TestFrameOrder();
        TestLastObservationRecordsInstance();
        TestNullMatcherRejected();
        TestManagerFollowsMatcher();
        TestBrokenMatcherRejected();
    } catch (const std::exception& error) {
        std::cerr << "test_object_track_manager failed: " << error.what() << std::endl;
        return 1;
    }

    std::cout << "test_object_track_manager passed" << std::endl;
    return 0;
}
