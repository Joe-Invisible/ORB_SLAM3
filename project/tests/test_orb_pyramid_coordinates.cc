// Checks how ORBextractor converts positions between its image pyramid and the
// full image. In the test image, the value of a pixel is its own column (or
// row). After shrinking, a pixel therefore shows which full-image position it
// comes from.
//
// The pixel values are whole numbers and are rounded again at every level.
// Random noise and averages over many pixels keep the rounding from adding up.
// cv::resize also darkens an 8-bit image by about 0.1 per level. That shifts the
// apparent position one way if the values rise along the image and the other way
// if they fall, so the mean of both is free of it.

#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "ORBextractor.h"

namespace
{

// Neither side is a multiple of the scale factors, so the sizes of the levels
// are rounded.
const cv::Size kImageSize(227, 187);
const int kLevels = 8;

// Added to every pixel to keep the noise above zero.
const int kValueOffset = 14;
const double kNoise = 4.0;

// A multiplication by 1.2^level is wrong by more than 1 px at the upper levels.
const double kTolerance = 0.1;

int LengthAlong(const cv::Size& size, bool alongX)
{
    return alongX ? size.width : size.height;
}

cv::Mat RampImage(bool alongX, bool rising)
{
    cv::RNG random(1);
    cv::Mat image(kImageSize, CV_8U);
    for(int y = 0; y < image.rows; ++y)
    {
        for(int x = 0; x < image.cols; ++x)
        {
            const int position = alongX ? x : y;
            const int ramp = rising ? position : LengthAlong(kImageSize, alongX) - 1 - position;
            const double value = ramp + kValueOffset + random.gaussian(kNoise);
            image.at<uchar>(y, x) = cv::saturate_cast<uchar>(value);
        }
    }
    return image;
}

// Mean difference between the converted position of a pixel and the one it comes
// from, for each quarter of a level.
std::vector<double> PositionErrors(const ORB_SLAM3::ORBextractor& extractor, int level, bool alongX, bool rising)
{
    const cv::Mat& image = extractor.mvImagePyramid[level];
    const int margin = 2;

    std::vector<double> sums(4, 0.0);
    std::vector<int> counts(4, 0);
    for(int y = margin; y < image.rows - margin; ++y)
    {
        for(int x = margin; x < image.cols - margin; ++x)
        {
            const double ramp = image.at<uchar>(y, x) - kValueOffset;
            const double source = rising ? ramp : LengthAlong(kImageSize, alongX) - 1 - ramp;
            const cv::Point2f converted = extractor.LevelToImage(cv::Point2f(x, y), level);

            const int quarter = 4 * (alongX ? x : y) / LengthAlong(image.size(), alongX);
            sums[quarter] += (alongX ? converted.x : converted.y) - source;
            ++counts[quarter];
        }
    }

    for(size_t i = 0; i < sums.size(); ++i)
        sums[i] /= counts[i];
    return sums;
}

void BuildPyramid(ORB_SLAM3::ORBextractor& extractor, const cv::Mat& image)
{
    std::vector<cv::KeyPoint> keypoints;
    cv::Mat descriptors;
    std::vector<int> lappingArea = {0, 0};
    extractor(image, cv::Mat(), keypoints, descriptors, lappingArea);
}

bool PositionsMatchTheImage(bool alongX)
{
    ORB_SLAM3::ORBextractor rising(500, 1.2f, kLevels, 20, 7);
    ORB_SLAM3::ORBextractor falling(500, 1.2f, kLevels, 20, 7);
    BuildPyramid(rising, RampImage(alongX, true));
    BuildPyramid(falling, RampImage(alongX, false));

    bool matches = true;
    for(int level = 0; level < kLevels; ++level)
    {
        const std::vector<double> risingErrors = PositionErrors(rising, level, alongX, true);
        const std::vector<double> fallingErrors = PositionErrors(falling, level, alongX, false);

        double largest = 0.0;
        for(size_t i = 0; i < risingErrors.size(); ++i)
            largest = std::max(largest, std::abs(risingErrors[i] + fallingErrors[i]) / 2);

        std::cout << "  level " << level << ": largest error " << largest << " px\n";
        matches = matches && largest < kTolerance;
    }
    return matches;
}

bool ConversionsAreInverse()
{
    ORB_SLAM3::ORBextractor extractor(500, 1.2f, kLevels, 20, 7);
    BuildPyramid(extractor, RampImage(true, true));

    for(int level = 0; level < kLevels; ++level)
    {
        const cv::Point2f position(31.f, 17.f);
        const cv::Point2f back = extractor.ImageToLevel(extractor.LevelToImage(position, level), level);
        if(std::hypot(back.x - position.x, back.y - position.y) > 1e-3)
            return false;
    }
    return true;
}

bool Report(const std::string& name, bool passed)
{
    std::cout << (passed ? "PASS " : "FAIL ") << name << std::endl;
    return passed;
}

} // namespace

int main()
{
    bool passed = Report("columns of every level match the image", PositionsMatchTheImage(true));
    passed = Report("rows of every level match the image", PositionsMatchTheImage(false)) && passed;
    passed = Report("conversions are inverse to each other", ConversionsAreInverse()) && passed;
    return passed ? 0 : 1;
}
