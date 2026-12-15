#include "project/visualisation/InstanceOverlay.h"

#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

using project_filtering::InstanceSegmentation;
using namespace project_visualisation;

namespace {

void Require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

cv::Vec3b ToPixel(const cv::Scalar& color) {
    return cv::Vec3b(static_cast<uchar>(color[0]), static_cast<uchar>(color[1]),
                     static_cast<uchar>(color[2]));
}

const cv::Vec3b Black(0, 0, 0);

// A 100x80 image with two 30x30 instances in rows 30-59. Instance 2 is
// added last, so it owns the overlap: instance 1 keeps columns 10-29,
// instance 2 has 30-59.
InstanceSegmentation TwoInstances() {
    InstanceSegmentation segmentation(cv::Size(100, 80));
    const cv::Mat full(30, 30, CV_8UC1, cv::Scalar(255));
    segmentation.setNextInstanceLabel(cv::Rect(10, 30, 30, 30), full, 0, 0.9f);
    segmentation.setNextInstanceLabel(cv::Rect(30, 30, 30, 30), full, 56, 0.8f);
    return segmentation;
}

InstanceAnnotation Annotate(int label, const cv::Scalar& color, const std::string& text = "") {
    InstanceAnnotation annotation;
    annotation.label = label;
    annotation.color = color;
    annotation.text = text;
    return annotation;
}

void TestPalette() {
    std::set<std::tuple<double, double, double>> distinct;
    for (int index = 0; index < 12; ++index) {
        const cv::Scalar color = PaletteColor(index);
        distinct.insert(std::make_tuple(color[0], color[1], color[2]));
    }
    Require(distinct.size() == 12, "The first 12 palette colours are distinct");
    Require(PaletteColor(3) == PaletteColor(15), "The palette repeats after 12 colours");
    Require(PaletteColor(-3) == PaletteColor(3), "Negative indices are accepted");
}

void TestClassNames() {
    Require(ClassName(0) == "person", "COCO class 0");
    Require(ClassName(56) == "chair", "COCO class 56");
    Require(ClassName(79) == "toothbrush", "Last COCO class");
    Require(ClassName(80) == "class 80", "Unknown class beyond COCO");
    Require(ClassName(-1) == "class -1", "Background class ID");
}

void TestToBgr() {
    const cv::Mat gray(4, 4, CV_8UC1, cv::Scalar(77));
    const cv::Mat fromGray = ToBgr(gray);
    Require(fromGray.type() == CV_8UC3, "Grayscale becomes BGR");
    Require(fromGray.at<cv::Vec3b>(0, 0) == cv::Vec3b(77, 77, 77), "Grayscale value kept");

    const cv::Mat color(4, 4, CV_8UC3, cv::Scalar(1, 2, 3));
    cv::Mat copy = ToBgr(color);
    copy.setTo(cv::Scalar(9, 9, 9));
    Require(color.at<cv::Vec3b>(0, 0) == cv::Vec3b(1, 2, 3), "Drawing on the copy leaves the source");
}

void TestFillAndOutline() {
    const InstanceSegmentation segmentation = TwoInstances();
    const cv::Scalar color(200, 100, 50);

    OverlayStyle filled;
    filled.fillOpacity = 1.0;
    filled.outlineThickness = 1;

    cv::Mat image(80, 100, CV_8UC3, cv::Scalar::all(0));
    DrawInstances(image, segmentation, {Annotate(1, color)}, filled);

    Require(image.at<cv::Vec3b>(45, 20) == ToPixel(color), "Inside instance 1 is filled");
    Require(image.at<cv::Vec3b>(45, 45) == Black, "Instance 2 is not annotated");
    Require(image.at<cv::Vec3b>(5, 80) == Black, "Background is untouched");

    OverlayStyle outlineOnly;
    outlineOnly.outlineThickness = 1;

    image.setTo(cv::Scalar::all(0));
    DrawInstances(image, segmentation, {Annotate(1, color)}, outlineOnly);

    Require(image.at<cv::Vec3b>(45, 20) == Black, "Outline-only leaves the inside");
    Require(image.at<cv::Vec3b>(45, 10) != Black, "Left edge of instance 1 is outlined");
    Require(image.at<cv::Vec3b>(45, 29) != Black, "Edge at the overlap is outlined");
}

void TestTag() {
    const InstanceSegmentation segmentation = TwoInstances();
    const cv::Scalar color(0, 230, 255);

    cv::Mat image(80, 100, CV_8UC3, cv::Scalar::all(0));
    DrawInstances(image, segmentation, {Annotate(1, color, "ID 1")});

    // At this font size the "ID 1" tag is 36x21 pixels with text in columns
    // 13-42. The box starts at (10, 30), leaving room for the tag above it,
    // in rows 9-29. Column 44 is tag padding, clear of text and outline.
    Require(image.at<cv::Vec3b>(12, 44) == ToPixel(color), "Tag drawn above the box");

    image.setTo(cv::Scalar::all(0));
    DrawInstances(image, segmentation, {Annotate(1, color)});
    Require(image.at<cv::Vec3b>(12, 44) == Black, "No tag without text");

    // A box at the top of the image gets its tag inside its top edge.
    InstanceSegmentation atTop(cv::Size(100, 80));
    atTop.setNextInstanceLabel(cv::Rect(10, 0, 30, 30), cv::Mat(30, 30, CV_8UC1, cv::Scalar(255)),
                               0, 0.9f);
    image.setTo(cv::Scalar::all(0));
    DrawInstances(image, atTop, {Annotate(1, color, "ID 1")});
    Require(image.at<cv::Vec3b>(12, 44) == ToPixel(color), "Tag drawn inside a box at the top");

    // An image smaller than the tag gets only the outline.
    InstanceSegmentation tiny(cv::Size(20, 10));
    tiny.setNextInstanceLabel(cv::Rect(10, 0, 10, 10), cv::Mat(10, 10, CV_8UC1, cv::Scalar(255)),
                              0, 0.9f);
    cv::Mat small(10, 20, CV_8UC3, cv::Scalar::all(0));
    DrawInstances(small, tiny, {Annotate(1, color, "ID 1")});
    Require(small.at<cv::Vec3b>(5, 2) == Black, "A tag larger than the image is skipped");
}

void TestInvalidInput() {
    const InstanceSegmentation segmentation = TwoInstances();

    cv::Mat image(80, 100, CV_8UC3, cv::Scalar::all(0));
    DrawInstances(image, segmentation,
                  {Annotate(0, cv::Scalar(255, 255, 255), "background"),
                   Annotate(99, cv::Scalar(255, 255, 255), "missing")});
    Require(cv::countNonZero(image.reshape(1)) == 0, "Invalid labels are skipped");

    DrawInstances(image, InstanceSegmentation(), {Annotate(1, cv::Scalar(255, 255, 255))});
    Require(cv::countNonZero(image.reshape(1)) == 0, "Unavailable segmentation draws nothing");

    bool rejected = false;
    try {
        cv::Mat wrongSize(10, 10, CV_8UC3, cv::Scalar::all(0));
        DrawInstances(wrongSize, segmentation, {Annotate(1, cv::Scalar(255, 255, 255))});
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    Require(rejected, "An image of another size is rejected");
}

void TestHeader() {
    const cv::Mat image(80, 100, CV_8UC3, cv::Scalar(10, 20, 30));
    const cv::Mat withHeader = AddHeader(image, "Header");

    Require(withHeader.rows == 110 && withHeader.cols == 100, "Header adds 30 rows");
    Require(withHeader.at<cv::Vec3b>(1, 99) == cv::Vec3b(25, 25, 25), "Header background");
    Require(withHeader.at<cv::Vec3b>(30, 0) == cv::Vec3b(10, 20, 30), "Image below the header");
}

}  // namespace

int main() {
    try {
        TestPalette();
        TestClassNames();
        TestToBgr();
        TestFillAndOutline();
        TestTag();
        TestInvalidInput();
        TestHeader();
    } catch (const std::exception& error) {
        std::cerr << "test_instance_overlay failed: " << error.what() << std::endl;
        return 1;
    }

    std::cout << "test_instance_overlay passed" << std::endl;
    return 0;
}
