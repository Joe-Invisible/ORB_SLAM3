#ifndef OBJECT_MEASUREMENT_H_
#define OBJECT_MEASUREMENT_H_

#include "project/object/ColourAppearance.h"
#include "project/object/ObjectFrameObservation.h"

#include <Eigen/Core>
#include <Eigen/StdVector>

#include <string>
#include <vector>

/*
 * 3D measurement of one segmented instance in one frame, in the camera frame
 * C_k of that frame (x right, y down, z forward, metres).
 *
 * The measurement is a Gaussian: an estimate of the object's centre with
 * its noise covariance, plus the spread of the object's visible points.
 * RGB-D depth produces it directly (DepthMeasurement.h). Monocular range
 * cues, such as a size prior or ground contact, can produce the same
 * structure later, with a noise covariance elongated along the viewing ray,
 * so the object state filter does not depend on where the range came from.
 *
 * See docs/OBJECT_REPRESENTATION.md, section 2 ("Derived measurements").
 */

namespace project_object {

struct ObjectMeasurement {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    // False when the instance could not be measured, e.g. too few pixels
    // with valid depth. The other fields are then meaningless.
    bool valid = false;

    // Estimated centre of the object in C_k.
    Eigen::Vector3d centre = Eigen::Vector3d::Zero();

    // Noise covariance of centre, in C_k.
    Eigen::Matrix3d noise = Eigen::Matrix3d::Identity();

    // Spread of the object around its centre, in C_k: the covariance of
    // its points. Describes only the visible part when truncated().
    Eigen::Matrix3d extent = Eigen::Matrix3d::Identity();

    // Part of the object is cut off, by the image border or by something
    // in front of it: on the left or right side (horizontally) or at the
    // top or bottom (vertically). The visible centre is then biased away
    // from the cut side, so the noise of centre is larger along that image
    // axis, and extent describes only the visible part.
    bool truncatedHorizontally = false;
    bool truncatedVertically = false;

    bool truncated() const { return truncatedHorizontally || truncatedVertically; }

    // Colour histogram of the instance (ColourAppearance.h). Independent of
    // valid: filled by the track manager when colour appearance is enabled
    // and the instance has enough pixels, empty otherwise.
    ColourHistogram colour;

    // Bookkeeping of how the measurement was made, for logs.
    int samples = 0;        // mask pixels examined
    int validDepth = 0;     // of those, with a usable depth
    int inliers = 0;        // of those, kept as belonging to the object
};

// Measurements of the instances of one frame, indexed by instance label.
// Entry 0 (background) and entries of invalid instances have valid == false.
using ObjectMeasurementList =
    std::vector<ObjectMeasurement, Eigen::aligned_allocator<ObjectMeasurement>>;

// Turns the instances of a segmented frame into 3D measurements.
class ObjectMeasurementSource {
public:
    virtual ~ObjectMeasurementSource() = default;

    // Short identifier for logs, e.g. "rgbd_depth".
    virtual std::string name() const = 0;

    // Returns one entry per element of frame.segmentation.instances.
    // frame.segmentation.available() is true.
    virtual ObjectMeasurementList measure(const ObjectFrameObservation& frame) const = 0;
};

}  // namespace project_object

#endif  /* OBJECT_MEASUREMENT_H_ */
