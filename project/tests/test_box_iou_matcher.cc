#include "project/object/BoxIoUMatcher.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using project_filtering::Instance;
using project_filtering::InstanceSegmentation;
using project_object::BoxIoU;
using project_object::BoxMatch;
using project_object::BoxMatchOptions;
using project_object::BoxIoUMatcher;
using project_object::MatchBoxes;
using project_object::ObjectFrameObservation;
using project_object::ObjectTrack;
using project_object::ObjectTrackList;
using project_object::TrackMatch;

namespace {

constexpr int Person = 0;
constexpr int Chair = 56;

void Require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void RequireNear(float actual, float expected, const std::string& message) {
    if (std::fabs(actual - expected) > 1e-5f) {
        throw std::runtime_error(message + ": expected " + std::to_string(expected) +
                                 ", got " + std::to_string(actual));
    }
}

// A full-height box covering columns [left, right) of a 10-pixel-tall strip.
// All boxes share the same rows, so the IoU of two boxes equals the
// overlap/union of their column intervals and can be checked by hand.
Instance Strip(int left, int right, int classId = Person) {
    Instance instance;
    instance.classId = classId;
    instance.score = 0.9f;
    instance.box = cv::Rect(left, 0, right - left, 10);
    return instance;
}

void RequireMatch(const BoxMatch& match, int previous, int current, const std::string& message) {
    Require(match.previous == previous && match.current == current,
            message + ": expected " + std::to_string(previous) + "->" + std::to_string(current) +
            ", got " + std::to_string(match.previous) + "->" + std::to_string(match.current));
}

void TestBoxIoU() {
    const cv::Rect box(0, 0, 10, 10);

    RequireNear(BoxIoU(box, box), 1.0f, "Identical boxes");
    RequireNear(BoxIoU(box, cv::Rect(20, 0, 10, 10)), 0.0f, "Disjoint boxes");
    RequireNear(BoxIoU(box, cv::Rect(10, 0, 10, 10)), 0.0f, "Boxes sharing only an edge");

    // Overlap 5x10 = 50, union 100 + 100 - 50 = 150.
    RequireNear(BoxIoU(box, cv::Rect(5, 0, 10, 10)), 1.0f / 3.0f, "Half-shifted boxes");

    // Inner 4x4 = 16 inside outer 100.
    RequireNear(BoxIoU(box, cv::Rect(3, 3, 4, 4)), 0.16f, "Contained box");

    RequireNear(BoxIoU(cv::Rect(), cv::Rect()), 0.0f, "Two empty boxes");
    RequireNear(BoxIoU(box, cv::Rect(2, 2, 0, 5)), 0.0f, "Zero-width box");
}

void TestEmptyInputs() {
    const std::vector<Instance> none;
    const std::vector<Instance> one = {Strip(0, 10)};

    Require(MatchBoxes(none, none).empty(), "Two empty lists");
    Require(MatchBoxes(none, one).empty(), "Empty previous list");
    Require(MatchBoxes(one, none).empty(), "Empty current list");
}

void TestSingleObjectMoves() {
    // [0,10) -> [2,12): overlap 8, union 12.
    const std::vector<BoxMatch> matches = MatchBoxes({Strip(0, 10)}, {Strip(2, 12)});

    Require(matches.size() == 1, "A slightly moved object must match");
    RequireMatch(matches[0], 0, 0, "Moved object");
    RequireNear(matches[0].iou, 8.0f / 12.0f, "Moved object IoU");
}

// Two previous objects both overlap the same current object. Only the
// better-overlapping one may claim it; the other is left unmatched.
void TestOneToOne() {
    const std::vector<Instance> previous = {
        Strip(0, 10),   // vs [3,13): overlap 7, union 13 -> 0.538
        Strip(8, 18),   // vs [3,13): overlap 5, union 15 -> 0.333
    };
    const std::vector<Instance> current = {Strip(3, 13)};

    const std::vector<BoxMatch> matches = MatchBoxes(previous, current);

    Require(matches.size() == 1, "One current instance must not be claimed twice");
    RequireMatch(matches[0], 0, 0, "One-to-one");
}

// Previous A's best partner is C, but B overlaps C even more. Greedy
// matching gives C to B, and A falls back to its second choice D.
void TestGreedyPrefersGlobalBest() {
    const std::vector<Instance> previous = {
        Strip(0, 10),   // A
        Strip(2, 12),   // B
    };
    const std::vector<Instance> current = {
        Strip(3, 13),   // C: A-C 7/13 = 0.538, B-C 9/11 = 0.818
        Strip(-5, 5),   // D: A-D 5/15 = 0.333, B-D 3/17 = 0.176
    };

    const std::vector<BoxMatch> matches = MatchBoxes(previous, current);

    Require(matches.size() == 2, "Both previous instances must find a partner");
    RequireMatch(matches[0], 1, 0, "Highest-IoU pair is accepted first");
    RequireMatch(matches[1], 0, 1, "Remaining instance takes its second choice");
    RequireNear(matches[0].iou, 9.0f / 11.0f, "B-C IoU");
    RequireNear(matches[1].iou, 5.0f / 15.0f, "A-D IoU");
}

void TestClassGate() {
    const std::vector<Instance> previous = {Strip(0, 10, Person)};
    const std::vector<Instance> current = {Strip(0, 10, Chair)};

    Require(MatchBoxes(previous, current).empty(),
            "Identical boxes of different classes must not match by default");

    BoxMatchOptions anyClass;
    anyClass.requireSameClass = false;
    Require(MatchBoxes(previous, current, anyClass).size() == 1,
            "Class gate must be possible to disable");
}

void TestThreshold() {
    // [0,10) vs [6,16): overlap 4, union 16 -> 0.25, below the 0.3 default.
    const std::vector<Instance> previous = {Strip(0, 10)};
    const std::vector<Instance> current = {Strip(6, 16)};

    Require(MatchBoxes(previous, current).empty(), "IoU below minIoU must not match");

    BoxMatchOptions loose;
    loose.minIoU = 0.25f;
    Require(MatchBoxes(previous, current, loose).size() == 1, "IoU equal to minIoU must match");

    // Touching but not overlapping boxes have IoU 0 and never match.
    BoxMatchOptions anyOverlap;
    anyOverlap.minIoU = 0.0f;
    Require(MatchBoxes(previous, {Strip(10, 20)}, anyOverlap).empty(),
            "Non-overlapping boxes must not match even with minIoU 0");
}

void TestAppearAndDisappear() {
    // A new object appears far from the existing one.
    std::vector<BoxMatch> matches = MatchBoxes({Strip(0, 10)}, {Strip(1, 11), Strip(50, 60)});
    Require(matches.size() == 1, "A newly appearing object must stay unmatched");
    RequireMatch(matches[0], 0, 0, "Existing object after appearance");

    // One of two objects disappears.
    matches = MatchBoxes({Strip(0, 10), Strip(50, 60)}, {Strip(51, 61)});
    Require(matches.size() == 1, "A disappearing object must stay unmatched");
    RequireMatch(matches[0], 1, 0, "Remaining object after disappearance");
}

// Instance vectors straight from InstanceSegmentation carry the background
// placeholder at index 0. It must be skipped, and returned indices must equal
// the per-pixel instance labels.
void TestSegmentationLabels() {
    const cv::Size imageSize(100, 20);
    InstanceSegmentation before(imageSize);
    InstanceSegmentation after(imageSize);

    const cv::Mat full(10, 10, CV_8UC1, cv::Scalar(255));
    before.setNextInstanceLabel(cv::Rect(0, 0, 10, 10), full, Person, 0.9f);
    before.setNextInstanceLabel(cv::Rect(50, 0, 10, 10), full, Chair, 0.8f);

    // Same objects detected in the opposite order, each shifted one column.
    after.setNextInstanceLabel(cv::Rect(51, 0, 10, 10), full, Chair, 0.8f);
    after.setNextInstanceLabel(cv::Rect(1, 0, 10, 10), full, Person, 0.9f);

    Require(before.count() == 2 && after.count() == 2, "Test setup created the instances");

    const std::vector<BoxMatch> matches = MatchBoxes(before.instances, after.instances);

    Require(matches.size() == 2, "Both segmented instances must match");
    for (const BoxMatch& match : matches) {
        Require(match.previous >= 1 && match.current >= 1,
                "The background placeholder must never be matched");
    }

    // Equal IoU, so the tie-break orders by previous label.
    RequireMatch(matches[0], 1, 2, "Person label");
    RequireMatch(matches[1], 2, 1, "Chair label");
}

// The ObjectMatcher adapter compares each track's last instance with the
// frame's instances, and reports track indices, instance labels and IoU.
void TestMatcherAdapter() {
    ObjectTrackList tracks(2);
    tracks[0].id = 7;
    tracks[0].classId = Chair;
    tracks[0].last.instance = Strip(50, 60, Chair);
    tracks[1].id = 9;
    tracks[1].classId = Person;
    tracks[1].last.instance = Strip(0, 10, Person);

    ObjectFrameObservation frame;
    frame.frame = 2;
    frame.segmentation = InstanceSegmentation(cv::Size(100, 20));
    const cv::Mat full(10, 10, CV_8UC1, cv::Scalar(255));
    frame.segmentation.setNextInstanceLabel(cv::Rect(2, 0, 10, 10), full, Person, 0.9f);
    frame.segmentation.setNextInstanceLabel(cv::Rect(80, 0, 10, 10), full, Chair, 0.9f);

    BoxIoUMatcher matcher;
    const std::vector<TrackMatch> matches = matcher.match(tracks, frame, {});

    Require(matches.size() == 1, "Only the person overlaps its track");
    Require(matches[0].track == 1, "Match refers to the track index, not the track ID");
    Require(matches[0].instance == 1, "Match refers to the instance label");
    RequireNear(matches[0].score, 8.0f / 12.0f, "Score is the box IoU");
}

}  // namespace

int main() {
    try {
        TestBoxIoU();
        TestEmptyInputs();
        TestSingleObjectMoves();
        TestOneToOne();
        TestGreedyPrefersGlobalBest();
        TestClassGate();
        TestThreshold();
        TestAppearAndDisappear();
        TestSegmentationLabels();
        TestMatcherAdapter();
    } catch (const std::exception& error) {
        std::cerr << "test_box_iou_matcher failed: " << error.what() << std::endl;
        return 1;
    }

    std::cout << "test_box_iou_matcher passed" << std::endl;
    return 0;
}
