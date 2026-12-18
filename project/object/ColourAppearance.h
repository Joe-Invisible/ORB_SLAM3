#ifndef COLOUR_APPEARANCE_H_
#define COLOUR_APPEARANCE_H_

#include "project/object/ObjectFrameObservation.h"

#include <vector>

/*
 * Colour appearance of a segmented instance: a normalised histogram of the
 * colours inside its mask, for re-identification
 * (docs/OBJECT_REPRESENTATION.md, sections 3 and 5, step 7).
 *
 * Bins
 *   Hue is only meaningful for pixels with enough saturation and
 *   brightness, so pixels are split in two groups:
 *     - chromatic (S >= minSaturation and V >= minValue): a hue x saturation
 *       histogram, hueBins x saturationBins;
 *     - achromatic (the rest: black, grey, white): a value histogram,
 *       valueBins.
 *   The two are concatenated and normalised to sum to 1, so black and white
 *   clothing, which hue cannot tell apart, still differ.
 *
 * Pixels
 *   The mask is eroded first, so boundary pixels that belong to the
 *   background do not count, and sampled on a grid of at most maxSamples
 *   pixels. Overlapping instances do not share pixels (InstanceSegmentation
 *   gives them to the higher-scoring instance), so an occluder's colours are
 *   not mixed in.
 *
 * Channel order
 *   The image is converted as if it were BGR. With RGB input the hues are
 *   permuted, consistently in every frame, so histograms remain comparable
 *   with each other. Single-channel images fill only the value bins.
 *
 * Lighting changes move pixels between bins; no colour constancy is applied.
 */

namespace project_object {

// Normalised histogram (sums to 1); empty when not computed.
using ColourHistogram = std::vector<float>;

struct ColourHistogramOptions {
    int hueBins = 16;
    int saturationBins = 4;
    int valueBins = 8;

    // Pixels below either threshold (0-255) count as achromatic.
    int minSaturation = 40;
    int minValue = 40;

    // Mask erosion radius in input-image pixels; 0 disables erosion.
    int erosionPixels = 2;

    // Upper limit on the number of mask pixels sampled.
    int maxSamples = 2000;

    // Instances with fewer sampled pixels get no histogram.
    int minPixels = 100;

    int binCount() const { return hueBins * saturationBins + valueBins; }
};

// Histogram of instance label of frame. Empty when the frame has no
// colour or greyscale 8-bit image, or too few mask pixels.
ColourHistogram ComputeColourHistogram(const ObjectFrameObservation& frame, int label,
                                       const ColourHistogramOptions& options);

// Bhattacharyya distance sqrt(1 - sum_i sqrt(a_i b_i)) of two normalised
// histograms of the same size: 0 for identical, 1 for disjoint histograms.
// Throws std::invalid_argument for empty or differently sized histograms.
double BhattacharyyaDistance(const ColourHistogram& a, const ColourHistogram& b);

// Moves model towards observation: model = (1 - weight) model + weight
// observation. An empty model becomes a copy of observation; an empty
// observation leaves model unchanged.
void BlendHistogram(ColourHistogram& model, const ColourHistogram& observation, float weight);

}  // namespace project_object

#endif  /* COLOUR_APPEARANCE_H_ */
