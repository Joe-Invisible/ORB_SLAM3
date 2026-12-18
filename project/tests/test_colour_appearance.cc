#include "project/object/ColourAppearance.h"

#include <opencv2/imgproc.hpp>

#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>

using project_filtering::InstanceSegmentation;
using project_object::BhattacharyyaDistance;
using project_object::BlendHistogram;
using project_object::ColourHistogram;
using project_object::ColourHistogramOptions;
using project_object::ComputeColourHistogram;
using project_object::ObjectFrameObservation;

namespace {

constexpr int Person = 0;

const cv::Scalar Red(30, 30, 200);       // BGR
const cv::Scalar Blue(200, 60, 30);
const cv::Scalar Black(15, 15, 15);
const cv::Scalar White(240, 240, 240);
const cv::Scalar Grey(128, 128, 128);

void Require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void RequireNear(double actual, double expected, double tolerance, const std::string& message) {
    if (std::abs(actual - expected) > tolerance) {
        throw std::runtime_error(message + ": expected " + std::to_string(expected) +
                                 " +- " + std::to_string(tolerance) + ", got " +
                                 std::to_string(actual));
    }
}

// A 160x120 grey image with one 30x80 person box of the given colour.
// border, when positive, paints a frame of that many pixels inside the box
// in borderColour, as a mask edge on the background would look.
ObjectFrameObservation PersonFrame(const cv::Scalar& colour, int border = 0,
                                   const cv::Scalar& borderColour = Grey) {
    const cv::Rect box(60, 20, 30, 80);

    ObjectFrameObservation frame;
    frame.image = cv::Mat(120, 160, CV_8UC3, Grey);
    frame.image(box).setTo(colour);
    if (border > 0) {
        cv::rectangle(frame.image, box, borderColour, border);
    }

    frame.segmentation = InstanceSegmentation(frame.image.size());
    const cv::Mat full(box.size(), CV_8UC1, cv::Scalar(255));
    frame.segmentation.setNextInstanceLabel(box, full, Person, 0.9f);
    return frame;
}

ColourHistogram HistogramOf(const ObjectFrameObservation& frame) {
    return ComputeColourHistogram(frame, 1, ColourHistogramOptions());
}

void TestNormalised() {
    const ColourHistogram histogram = HistogramOf(PersonFrame(Red));
    Require(static_cast<int>(histogram.size()) == ColourHistogramOptions().binCount(),
            "Histogram has every bin");
    RequireNear(std::accumulate(histogram.begin(), histogram.end(), 0.0), 1.0, 1e-5,
                "Histogram sums to 1");
}

void TestDistances() {
    const ColourHistogram red = HistogramOf(PersonFrame(Red));
    const ColourHistogram blue = HistogramOf(PersonFrame(Blue));
    const ColourHistogram black = HistogramOf(PersonFrame(Black));
    const ColourHistogram white = HistogramOf(PersonFrame(White));

    RequireNear(BhattacharyyaDistance(red, red), 0.0, 1e-3, "Same colour");
    RequireNear(BhattacharyyaDistance(red, blue), 1.0, 1e-3, "Different hues");
    RequireNear(BhattacharyyaDistance(black, white), 1.0, 1e-3,
                "Black and white differ through the value bins");
    RequireNear(BhattacharyyaDistance(red, black), 1.0, 1e-3, "Chromatic against achromatic");
}

// Erosion keeps a 2-pixel frame of background colour at the mask edge out
// of the histogram.
void TestErosionIgnoresEdge() {
    const ColourHistogram clean = HistogramOf(PersonFrame(Red));
    const ColourHistogram edged = HistogramOf(PersonFrame(Red, 2, White));
    RequireNear(BhattacharyyaDistance(clean, edged), 0.0, 0.05, "Edge pixels are not counted");

    ColourHistogramOptions noErosion;
    noErosion.erosionPixels = 0;
    const ColourHistogram unEroded =
        ComputeColourHistogram(PersonFrame(Red, 2, White), 1, noErosion);
    Require(BhattacharyyaDistance(clean, unEroded) > 0.1, "Without erosion the edge counts");
}

void TestGreyscaleAndMissingInput() {
    ObjectFrameObservation grey = PersonFrame(White);
    cv::cvtColor(grey.image, grey.image, cv::COLOR_BGR2GRAY);
    const ColourHistogram histogram = HistogramOf(grey);
    Require(!histogram.empty(), "Greyscale images give a value histogram");
    RequireNear(BhattacharyyaDistance(histogram, HistogramOf(PersonFrame(White))), 0.0, 1e-3,
                "White greyscale matches white colour");

    ObjectFrameObservation noImage = PersonFrame(Red);
    noImage.image = cv::Mat();
    Require(HistogramOf(noImage).empty(), "No image, no histogram");

    ColourHistogramOptions demanding;
    demanding.minPixels = 100000;
    Require(ComputeColourHistogram(PersonFrame(Red), 1, demanding).empty(),
            "Too few pixels, no histogram");
}

void TestBlend() {
    const ColourHistogram red = HistogramOf(PersonFrame(Red));
    const ColourHistogram blue = HistogramOf(PersonFrame(Blue));

    ColourHistogram model;
    BlendHistogram(model, red, 0.1f);
    Require(model == red, "An empty model becomes the observation");

    BlendHistogram(model, blue, 0.5f);
    RequireNear(BhattacharyyaDistance(model, red), BhattacharyyaDistance(model, blue), 1e-6,
                "Half-way blend is equally far from both");

    BlendHistogram(model, ColourHistogram(), 0.5f);
    RequireNear(std::accumulate(model.begin(), model.end(), 0.0), 1.0, 1e-5,
                "An empty observation leaves the model unchanged");

    bool thrown = false;
    try {
        BhattacharyyaDistance(red, ColourHistogram());
    } catch (const std::invalid_argument&) {
        thrown = true;
    }
    Require(thrown, "Distance to an empty histogram is rejected");
}

}  // namespace

int main() {
    try {
        TestNormalised();
        TestDistances();
        TestErosionIgnoresEdge();
        TestGreyscaleAndMissingInput();
        TestBlend();
    } catch (const std::exception& error) {
        std::cerr << "test_colour_appearance failed: " << error.what() << '\n';
        return 1;
    }
    std::cout << "test_colour_appearance passed\n";
    return 0;
}
