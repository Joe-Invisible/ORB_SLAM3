#include "project/object/BoxIoUMatcher.h"
#include "project/object/DepthMeasurement.h"
#include "project/object/GaussianMatcher.h"
#include "project/object/ObjectTrackManager.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using project_filtering::InstanceSegmentation;
using project_object::BoxIoUMatcher;
using project_object::DepthMeasurementSource;
using project_object::GaussianMatcher;
using project_object::ObjectFrameObservation;
using project_object::ObjectMeasurementSource;
using project_object::ObjectMatcher;
using project_object::ObjectTrack;
using project_object::ObjectTrackManager;
using project_object::StateTrackingOptions;
using project_object::TrackAssignment;

namespace {

constexpr int Person = 0;
constexpr double FrameRate = 30.0;

const cv::Size ImageSize(160, 120);
constexpr double Focal = 100.0;

void Require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

// A person 0.5 m wide and 1.7 m tall, centred at height 0 (the optical
// axis), at constant depth, walking sideways at constant speed.
struct Walker {
    double x0 = 0.0;      // m, at t = 0
    double depth = 2.0;   // m
    double speed = 0.0;   // m/s along x
    float score = 0.9f;
    cv::Scalar colour = cv::Scalar(30, 30, 200);   // BGR

    double x(double t) const { return x0 + speed * t; }

    cv::Rect box(double t) const {
        const double u = ImageSize.width / 2.0 + Focal * x(t) / depth;
        const double v = ImageSize.height / 2.0;
        const double width = Focal * 0.5 / depth;
        const double height = Focal * 1.7 / depth;
        const cv::Rect box(static_cast<int>(std::lround(u - width / 2.0)),
                           static_cast<int>(std::lround(v - height / 2.0)),
                           static_cast<int>(std::lround(width)),
                           static_cast<int>(std::lround(height)));
        return box & cv::Rect(cv::Point(0, 0), ImageSize);
    }
};

struct RenderedFrame {
    ObjectFrameObservation observation;
    // Instance label of each walker, or -1 when it was not detected.
    std::vector<int> labels;
};

// Renders colour, depth and instance labels of the walkers in front of a
// grey wall at 6 m, from a static camera at the world origin. Nearer walkers hide
// farther ones; a walker with less than 30% of its box visible is not
// detected, as a detector would miss it.
RenderedFrame Render(unsigned long frame, const std::vector<Walker>& walkers) {
    const double t = frame / FrameRate;

    RenderedFrame rendered;
    ObjectFrameObservation& observation = rendered.observation;
    observation.frame = frame;
    observation.timestamp = t;
    observation.hasPose = true;
    observation.camera.fx = static_cast<float>(Focal);
    observation.camera.fy = static_cast<float>(Focal);
    observation.camera.cx = ImageSize.width / 2.0f;
    observation.camera.cy = ImageSize.height / 2.0f;
    observation.camera.imageSize = ImageSize;
    observation.depth = cv::Mat(ImageSize, CV_32FC1, cv::Scalar(6.0f));
    observation.image = cv::Mat(ImageSize, CV_8UC3, cv::Scalar(128, 128, 128));
    observation.segmentation = InstanceSegmentation(ImageSize);

    // Nearest first, so it claims overlapping pixels.
    std::vector<std::size_t> order(walkers.size());
    for (std::size_t i = 0; i < order.size(); ++i) {
        order[i] = i;
    }
    std::sort(order.begin(), order.end(), [&walkers](std::size_t a, std::size_t b) {
        return walkers[a].depth < walkers[b].depth;
    });

    rendered.labels.assign(walkers.size(), -1);
    InstanceSegmentation& segmentation = observation.segmentation;

    for (std::size_t index : order) {
        const Walker& walker = walkers[index];
        const cv::Rect box = walker.box(t);
        if (box.area() == 0) {
            continue;
        }

        const cv::Mat owned = segmentation.labels(box) == InstanceSegmentation::BackgroundLabel;
        cv::Mat depthInBox = observation.depth(box);
        depthInBox.setTo(static_cast<float>(walker.depth), owned);
        cv::Mat imageInBox = observation.image(box);
        imageInBox.setTo(walker.colour, owned);

        if (cv::countNonZero(owned) < 0.3 * box.area()) {
            continue;
        }
        rendered.labels[index] = static_cast<int>(segmentation.instances.size());
        segmentation.setNextInstanceLabel(box, owned, Person, walker.score);
    }
    return rendered;
}

// Geometric only, or with colour appearance.
ObjectTrackManager GaussianManager(bool useColour = false) {
    project_object::GaussianMatchOptions matchOptions;
    matchOptions.useColour = useColour;
    StateTrackingOptions stateOptions;
    stateOptions.useColour = useColour;

    std::unique_ptr<ObjectMatcher> matcher(new GaussianMatcher(matchOptions));
    std::unique_ptr<ObjectMeasurementSource> source(new DepthMeasurementSource());

    project_object::ObjectTrackOptions tracks;
    tracks.maxFrameGap = 90;
    return ObjectTrackManager(std::move(matcher), std::move(source), stateOptions, tracks);
}

const ObjectTrack* FindTrack(const ObjectTrackManager& manager, int id) {
    for (const ObjectTrack& track : manager.tracks()) {
        if (track.id == id) {
            return &track;
        }
    }
    return nullptr;
}

// Track IDs given to each walker over a run, and the number of tracks made.
struct RunResult {
    std::vector<std::set<int>> idsOfWalker;
    int created = 0;
    int framesHidden = 0;   // frames in which some walker was not detected
};

RunResult Run(ObjectTrackManager& manager, const std::vector<Walker>& walkers, int frames) {
    RunResult result;
    result.idsOfWalker.resize(walkers.size());

    for (int k = 1; k <= frames; ++k) {
        const RenderedFrame rendered = Render(static_cast<unsigned long>(k), walkers);
        const std::vector<TrackAssignment> assignments = manager.update(rendered.observation);

        bool someoneHidden = false;
        for (std::size_t w = 0; w < walkers.size(); ++w) {
            const int label = rendered.labels[w];
            if (label < 0) {
                someoneHidden = true;
                continue;
            }
            const TrackAssignment& assignment = assignments[label];
            if (assignment.track >= 0) {
                result.idsOfWalker[w].insert(assignment.track);
            }
            if (assignment.created) {
                result.created += 1;
            }
        }
        if (someoneHidden) {
            result.framesHidden += 1;
        }
    }
    return result;
}

// Two people cross: A in front at 2 m walking right, B behind at 3.5 m
// walking left. B is hidden behind A for several frames.
std::vector<Walker> CrossingWalkers() {
    Walker a;
    a.x0 = -1.0;
    a.depth = 2.0;
    a.speed = 1.0;

    Walker b;
    b.x0 = 1.4;
    b.depth = 3.5;
    b.speed = -1.0;
    b.colour = cv::Scalar(200, 60, 30);
    return {a, b};
}

void TestCrossingKeepsIdentities(bool useColour) {
    const std::vector<Walker> walkers = CrossingWalkers();
    const std::string mode = useColour ? " (colour)" : " (geometric)";

    ObjectTrackManager manager = GaussianManager(useColour);
    const RunResult result = Run(manager, walkers, 60);

    Require(result.framesHidden > 3, "The scene hides B for longer than the baseline's miss limit");
    Require(result.idsOfWalker[0].size() == 1, "A keeps one track ID" + mode);
    Require(result.idsOfWalker[1].size() == 1, "B keeps one track ID through the occlusion" + mode);
    Require(*result.idsOfWalker[0].begin() != *result.idsOfWalker[1].begin(),
            "A and B have different IDs" + mode);
    Require(result.created == 2, "Only two tracks are created" + mode);

    // The state reflects the walkers' motion.
    const ObjectTrack* b = FindTrack(manager, *result.idsOfWalker[1].begin());
    Require(b != nullptr && b->state.initialised, "B's track is alive with a state" + mode);
    Require(std::abs(b->state.velocity().x() - walkers[1].speed) < 0.2,
            "B's estimated velocity is close to its walking speed" + mode);
    Require(useColour == !b->appearance.empty(), "Appearance model only with colour" + mode);
}

// A walks out of the image on the right. Shortly after, a second person
// walks in at the same border: someone else (other colour), or A coming
// back (same colour). Geometry alone cannot tell the two apart.
std::vector<Walker> ReentryWalkers(bool samePerson) {
    // At 2 m the image spans x = -1.6 to 1.6 m and a person's box is
    // 0.5 m wide, so a person is fully outside beyond x = 1.85 m.
    Walker leaving;
    leaving.x0 = 0.6;
    leaving.depth = 2.0;
    leaving.speed = 1.5;   // gone after 0.83 s (frame 25)

    Walker entering = leaving;
    entering.x0 = 3.7;     // appears after 1.23 s (frame 37), walking back
    entering.speed = -1.5;
    if (!samePerson) {
        entering.colour = cv::Scalar(200, 60, 30);
    }
    return {leaving, entering};
}

// Track IDs of the person who left and of the person who entered.
std::pair<int, int> ReentryIds(bool samePerson, bool useColour) {
    const std::vector<Walker> walkers = ReentryWalkers(samePerson);

    ObjectTrackManager manager = GaussianManager(useColour);
    const RunResult result = Run(manager, walkers, 60);
    Require(result.idsOfWalker[0].size() == 1 && result.idsOfWalker[1].size() == 1,
            "Each walker has one ID while visible");
    return {*result.idsOfWalker[0].begin(), *result.idsOfWalker[1].begin()};
}

void TestReentry() {
    // The scene is ambiguous for geometry: it gives the newcomer the
    // leaving person's ID, as in the TUM walking_xyz review.
    const std::pair<int, int> geometric = ReentryIds(false, false);
    Require(geometric.first == geometric.second,
            "Geometry alone re-uses the ID for a different person");

    const std::pair<int, int> other = ReentryIds(false, true);
    Require(other.first != other.second, "Colour gives a different person a new ID");

    const std::pair<int, int> same = ReentryIds(true, true);
    Require(same.first == same.second, "Colour keeps the ID of the same person coming back");
}

// The same scene with the box IoU baseline: B's track is deleted while B is
// hidden and B comes back with a new ID. This confirms the scene exercises
// the occlusion handling of the state model.
void TestBaselineFragmentsOnCrossing() {
    std::unique_ptr<ObjectMatcher> matcher(new BoxIoUMatcher());
    ObjectTrackManager manager(std::move(matcher));

    const RunResult result = Run(manager, CrossingWalkers(), 60);
    Require(result.idsOfWalker[1].size() > 1, "Box IoU gives B a new ID after the occlusion");
}

void TestBirthNeedsScoreAndDepth() {
    Walker weak;
    weak.score = 0.3f;

    ObjectTrackManager manager = GaussianManager();
    RenderedFrame rendered = Render(1, {weak});
    std::vector<TrackAssignment> assignments = manager.update(rendered.observation);
    Require(assignments[1].track == -1, "Low score instance starts no track");
    Require(manager.tracks().empty(), "No track for a low score");

    Walker strong;
    rendered = Render(2, {strong});
    rendered.observation.depth.setTo(0.0f);
    assignments = manager.update(rendered.observation);
    Require(assignments[1].track == -1, "Instance without depth starts no track");

    rendered = Render(3, {strong});
    assignments = manager.update(rendered.observation);
    Require(assignments[1].created, "Confident instance with depth starts a track");
    Require(std::abs(manager.tracks()[0].existence - strong.score) < 1e-6,
            "Initial existence is the detection score");
}

void TestVisibleMissesEndTrack() {
    Walker walker;
    ObjectTrackManager manager = GaussianManager();
    for (unsigned long k = 1; k <= 5; ++k) {
        manager.update(Render(k, {walker}).observation);
    }
    Require(manager.tracks().size() == 1, "Track after five frames");

    // The person vanishes while the view in front of the wall is clear.
    double previous = manager.tracks()[0].existence;
    unsigned long k = 6;
    for (; k <= 20 && !manager.tracks().empty(); ++k) {
        manager.update(Render(k, {}).observation);
        if (!manager.tracks().empty()) {
            Require(manager.tracks()[0].existence < previous, "Existence falls with each miss");
            previous = manager.tracks()[0].existence;
        }
    }
    Require(manager.tracks().empty(), "Track is deleted after visible misses");
    Require(k <= 12, "Deletion takes only a few frames");
}

void TestMapChangeKeepsIdentity() {
    Walker walker;
    walker.speed = 0.3;

    ObjectTrackManager manager = GaussianManager();
    for (unsigned long k = 1; k <= 5; ++k) {
        manager.update(Render(k, {walker}).observation);
    }
    const int id = manager.tracks()[0].id;

    RenderedFrame rendered = Render(6, {walker});
    rendered.observation.map = 1;
    const std::vector<TrackAssignment> assignments = manager.update(rendered.observation);

    Require(assignments[1].track == id, "Identity survives the map change");
    Require(!assignments[1].stateUpdated, "The old state is not updated across maps");
    Require(manager.tracks()[0].state.initialised && manager.tracks()[0].state.map == 1,
            "State restarts in the new map");
}

}  // namespace

int main() {
    try {
        TestCrossingKeepsIdentities(false);
        TestCrossingKeepsIdentities(true);
        TestReentry();
        TestBaselineFragmentsOnCrossing();
        TestBirthNeedsScoreAndDepth();
        TestVisibleMissesEndTrack();
        TestMapChangeKeepsIdentity();
    } catch (const std::exception& error) {
        std::cerr << "test_gaussian_tracking failed: " << error.what() << '\n';
        return 1;
    }
    std::cout << "test_gaussian_tracking passed\n";
    return 0;
}
