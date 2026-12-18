#ifndef DEPTH_MEASUREMENT_H_
#define DEPTH_MEASUREMENT_H_

#include "project/object/ObjectMeasurement.h"

/*
 * RGB-D measurement of a segmented instance: its mask pixels back-projected
 * with the registered depth image.
 *
 * Steps, for one instance:
 *   1. Erode the mask, so pixels on the boundary, whose depth often belongs
 *      to the background, are not used. Small masks fall back to the
 *      uneroded mask.
 *   2. Sample the mask on a regular grid (at most maxSamples pixels) and
 *      read the depth at each sample, mapping input-image pixels to the
 *      tracked image by the ratio of the two sizes (nearest pixel).
 *   3. Reject background and foreground depths: find the most populated
 *      depth interval (the mode), keep depths within depthBand of it, then
 *      keep depths within a robust band (median +- madGate * sigma_MAD).
 *   4. Back-project the inliers, undistorting their pixels with the
 *      tracked image's calibration, and take their mean and covariance:
 *      the visible-surface centroid and spread S.
 *   5. Find cut-off sides. A side is cut off when the box touches the image
 *      border there, or when, for at least truncationFraction of the mask's
 *      rows (left/right) or columns (top/bottom), the depth just outside
 *      the mask edge is nearer than the object by more than occluderMargin:
 *      something in front hides that part of the object.
 *
 * Assumptions, fixed for the first version:
 *   - Surface to centre. The camera sees the front surface of the object,
 *     so the surface centroid is shifted away from the camera along the
 *     viewing ray by halfThickness (about 0.15 m for a person). The extent
 *     gains the variance of a slab of that thickness along the ray, since
 *     a single view cannot measure it.
 *   - Noise. The covariance of the centre is
 *         noise = centreNoiseScale^2 * S
 *               + (depthNoiseCoefficient * Z^2)^2 * r r^T
 *               + minimumNoise^2 * I
 *               + truncationNoise^2 * (e_x e_x^T if cut off left or right)
 *               + truncationNoise^2 * (e_y e_y^T if cut off top or bottom)
 *     where r is the unit viewing ray, Z the centre's depth, and e_x, e_y
 *     the camera's x and y axes. The first
 *     term stands for the centroid moving with occlusion, pose and mask
 *     errors, which scale with the object's size; the second is the depth
 *     sensor's error, quadratic in depth for structured-light and stereo
 *     sensors (1.425e-3 Z^2 m for the Kinect v1 of TUM RGB-D, Khoshelham and
 *     Elberink 2012). The truncation terms stand for the unknown size of
 *     the hidden part: about half a person's width by default. Camera pose
 *     uncertainty is not included.
 */

namespace project_object {

struct DepthMeasurementOptions {
    // Mask erosion radius in input-image pixels; 0 disables erosion.
    int erosionPixels = 2;

    // Upper limit on the number of mask pixels sampled per instance.
    int maxSamples = 1500;

    // Depths outside [minDepth, maxDepth] metres are treated as missing.
    float minDepth = 0.2f;
    float maxDepth = 8.0f;

    // Width of the histogram bins used to find the depth mode, in metres,
    // and the number of neighbouring bins on each side summed with a bin.
    float modeBinWidth = 0.05f;
    int modeWindowBins = 2;

    // Depths farther than this from the mode are rejected, in metres.
    float depthBand = 0.5f;

    // Robust band around the median of the remaining depths:
    // max(madGate * 1.4826 * MAD, minimumBand).
    float madGate = 3.0f;
    float minimumBand = 0.1f;

    // An instance with fewer inliers than this is not measured.
    int minInliers = 20;

    // Surface-to-centre offset along the viewing ray, in metres.
    float halfThickness = 0.15f;

    // Noise model; see the comment at the top of this file.
    float centreNoiseScale = 0.5f;
    float depthNoiseCoefficient = 1.425e-3f;
    float minimumNoise = 0.02f;

    // A box within this many input-image pixels of the image border counts
    // as cut off on that side.
    int borderMargin = 2;

    // Occluder test: depth is probed this many tracked-image pixels outside
    // the mask edge, and counts as an occluder when nearer than the object
    // by more than occluderMargin metres. A side is cut off when at least
    // truncationFraction of the probed rows or columns have an occluder.
    int occluderProbePixels = 4;
    float occluderMargin = 0.3f;
    float truncationFraction = 0.3f;

    // Added standard deviation of the centre along a cut-off image axis, in
    // metres.
    float truncationNoise = 0.25f;
};

// Measures one instance of frame. Returns an invalid measurement when the
// frame has no depth image or calibration, or the instance has too few
// inliers. label must index a valid instance of frame.segmentation.
ObjectMeasurement MeasureInstanceDepth(const ObjectFrameObservation& frame, int label,
                                       const DepthMeasurementOptions& options);

// Measurement source for RGB-D input.
class DepthMeasurementSource : public ObjectMeasurementSource {
public:
    explicit DepthMeasurementSource(const DepthMeasurementOptions& options =
                                        DepthMeasurementOptions());

    std::string name() const override { return "rgbd_depth"; }

    ObjectMeasurementList measure(const ObjectFrameObservation& frame) const override;

    const DepthMeasurementOptions& options() const { return options_; }

private:
    DepthMeasurementOptions options_;
};

}  // namespace project_object

#endif  /* DEPTH_MEASUREMENT_H_ */
