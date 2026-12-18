#ifndef BOX_IOU_MATCHER_H_
#define BOX_IOU_MATCHER_H_

#include "project/filtering/InstanceSegmentation.h"
#include "project/object/ObjectMatcher.h"

#include <opencv2/core.hpp>

#include <string>
#include <vector>

/*
 * Association of segmented instances by bounding-box overlap.
 *
 * Boxes are compared in image pixels with no motion compensation, so the
 * matcher assumes objects move only a little between the two inputs. Large
 * camera motion or long gaps between frames lower the IoU of the same object
 * and can leave it unmatched.
 */

namespace project_object {

// One accepted correspondence between two instance lists.
struct BoxMatch {
    int previous = -1;   // Index into the previous instance vector.
    int current = -1;    // Index into the current instance vector.
    float iou = 0.0f;    // Box IoU of the pair, in (0, 1].
};

struct BoxMatchOptions {
    // Pairs with IoU below this are never matched. Pairs that do not overlap
    // are never matched, even when minIoU is 0.
    float minIoU = 0.3f;

    // Only match instances with the same model class ID.
    bool requireSameClass = true;
};

// Intersection over union of two boxes; 0 when either box is empty.
float BoxIoU(const cv::Rect& a, const cv::Rect& b);

// One-to-one greedy matching by box IoU.
//
// Every allowed pair is scored, then pairs are accepted from the highest IoU
// down, skipping any pair whose previous or current instance is already
// matched. Equal IoUs are broken by the lower previous index, then the lower
// current index, so the result is deterministic.
//
// Entries that are not valid instances (Instance::isValid() is false), such
// as the background placeholder at InstanceSegmentation::instances[0], are
// skipped. Returned indices refer to positions in the given vectors, so for
// InstanceSegmentation::instances they equal the per-pixel instance labels.
//
// Instances absent from the result are unmatched: a previous instance that
// disappeared, or a current instance that newly appeared.
//
// The result is ordered by acceptance, i.e. by descending IoU.
std::vector<BoxMatch> MatchBoxes(const std::vector<project_filtering::Instance>& previous,
                                 const std::vector<project_filtering::Instance>& current,
                                 const BoxMatchOptions& options = BoxMatchOptions());

// ObjectMatcher that compares each track's last box with the boxes of the
// current frame using MatchBoxes. TrackMatch::score is the box IoU.
// Stateless.
class BoxIoUMatcher : public ObjectMatcher {
public:
    explicit BoxIoUMatcher(const BoxMatchOptions& options = BoxMatchOptions());

    std::string name() const override { return "box_iou"; }

    // measurements are not used.
    std::vector<TrackMatch> match(const ObjectTrackList& tracks,
                                  const ObjectFrameObservation& frame,
                                  const ObjectMeasurementList& measurements) override;

private:
    BoxMatchOptions options_;
};

}  // namespace project_object

#endif  /* BOX_IOU_MATCHER_H_ */
