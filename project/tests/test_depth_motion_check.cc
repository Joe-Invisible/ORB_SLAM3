// Checks DepthMotionCheck in a simple simulated room: a wall, a pillar and a
// cabinet that stand still, and a box that moves.

#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

#include "project/filtering/DepthMotionCheck.h"

namespace
{

using project_filtering::DepthMotionCheck;
using project_filtering::DepthMotionOptions;

const cv::Size kImageSize(640, 480);
const cv::Matx33f kCameraMatrix(540.f, 0.f, 320.f,
                                0.f, 540.f, 240.f,
                                0.f, 0.f, 1.f);
const std::vector<float> kDistortion = {0.04f, -0.10f, 0.f, 0.f, 0.f};
const float kWallDepth = 3.f;
const double kFrameSeconds = 1.0 / 30.0;

// Axis-aligned box in world coordinates.
struct Box
{
    Eigen::Vector3f low;
    Eigen::Vector3f high;
};

// Distance along a ray to a box, or a very large number.
float HitBox(const Box& box, const Eigen::Vector3f& origin, const Eigen::Vector3f& direction)
{
    float enter = 0.f;
    float leave = 1e9f;
    for (int axis = 0; axis < 3; ++axis)
    {
        const float a = (box.low[axis] - origin[axis]) / direction[axis];
        const float b = (box.high[axis] - origin[axis]) / direction[axis];
        enter = std::max(enter, std::min(a, b));
        leave = std::min(leave, std::max(a, b));
    }
    return enter < leave ? enter : 1e9f;
}

class Scene
{
public:
    Scene()
    {
        std::vector<cv::Point2f> pixels;
        for (int y = 0; y < kImageSize.height; ++y)
            for (int x = 0; x < kImageSize.width; ++x)
                pixels.emplace_back(x + 0.5f, y + 0.5f);
        cv::undistortPoints(pixels, rays_, kCameraMatrix, kDistortion);
    }

    // Draws the depth image. onBox marks the pixels that show the moving box.
    void Draw(const Sophus::SE3f& cameraToWorld, const Box* movingBox, cv::Mat& depth, cv::Mat& onBox) const
    {
        const Box pillar = {{-0.9f, -5.f, 1.8f}, {-0.6f, 5.f, 2.1f}};

        // Far outside the first view, where the distortion model folds back.
        const Box cabinet = {{2.0f, -5.f, 1.2f}, {3.0f, 5.f, 1.8f}};
        depth.create(kImageSize, CV_32F);
        onBox = cv::Mat::zeros(kImageSize, CV_8U);

        for (int i = 0; i < kImageSize.area(); ++i)
        {
            // Small offsets avoid divisions by zero.
            const Eigen::Vector3f ray(rays_[i].x + 1e-6f, rays_[i].y + 1e-6f, 1.f);
            const Eigen::Vector3f origin = cameraToWorld.translation();
            const Eigen::Vector3f direction = cameraToWorld.so3() * ray;

            float nearest = (kWallDepth - origin.z()) / direction.z();
            nearest = std::min(nearest, HitBox(pillar, origin, direction));
            nearest = std::min(nearest, HitBox(cabinet, origin, direction));
            if (movingBox)
            {
                const float distance = HitBox(*movingBox, origin, direction);
                if (distance < nearest)
                {
                    nearest = distance;
                    onBox.at<unsigned char>(i) = 255;
                }
            }
            depth.at<float>(i) = nearest;
        }
    }

private:
    std::vector<cv::Point2f> rays_;
};

struct Shares
{
    float found = 0.f;  // marked share of the moving box
    float wrong = 0.f;  // marked share of the room
};

Shares Compare(const cv::Mat& mask, const cv::Mat& onBox)
{
    // The mask is widened on purpose: ignore a margin around the box.
    cv::Mat nearBox;
    cv::dilate(onBox, nearBox, cv::Mat::ones(33, 33, CV_8U));
    const cv::Mat room = nearBox == 0;

    Shares shares;
    shares.found = cv::countNonZero(mask & onBox) / std::max(1.f, static_cast<float>(cv::countNonZero(onBox)));
    shares.wrong = cv::countNonZero(mask & room) / std::max(1.f, static_cast<float>(cv::countNonZero(room)));
    return shares;
}

bool Report(const std::string& name, bool passed, float value)
{
    std::cout << (passed ? "passed: " : "FAILED: ") << name << " (" << value << ")" << std::endl;
    return passed;
}

Box BoxAt(float x, float z)
{
    return {{x, -0.4f, z}, {x + 0.8f, 0.5f, z + 0.3f}};
}

// The camera turns and moves past the pillar. Nothing may be marked, neither
// what the pillar uncovers nor what enters the image at its border.
bool StaticRoomStaysUnmarked(const Scene& scene)
{
    DepthMotionCheck check(kCameraMatrix, kDistortion, kImageSize, DepthMotionOptions());
    float worst = 0.f;
    for (int i = 0; i < 90; ++i)
    {
        const float time = i * kFrameSeconds;
        const Sophus::SE3f cameraToWorld(Sophus::SO3f::rotY(0.30f * time), Eigen::Vector3f(0.3f * time, 0.f, 0.f));
        cv::Mat depth;
        cv::Mat onBox;
        scene.Draw(cameraToWorld, nullptr, depth, onBox);
        const cv::Mat mask = check.FindMoving(depth, time, cameraToWorld.inverse(), true);
        check.Update(cameraToWorld.inverse(), true);
        worst = std::max(worst, Compare(mask, onBox).wrong);
    }
    return Report("static room stays unmarked", worst < 0.01f, worst);
}

// A box moves into the view, stands still, and then belongs to the room.
bool MovingBoxIsMarkedUntilItStops(const Scene& scene)
{
    DepthMotionCheck check(kCameraMatrix, kDistortion, kImageSize, DepthMotionOptions());
    const double stopTime = 2.5;
    float leastFound = 1.f;
    float mostWrong = 0.f;
    float foundAfterStop = 1.f;
    bool remainsReleased = true;

    for (int i = 0; i < 240; ++i)
    {
        const double time = i * kFrameSeconds;
        const Box box = BoxAt(1.6f - 0.7f * std::min(time, stopTime), 1.5f);
        cv::Mat depth;
        cv::Mat onBox;
        scene.Draw(Sophus::SE3f(), &box, depth, onBox);
        const cv::Mat mask = check.FindMoving(depth, time, Sophus::SE3f(), true);
        check.Update(Sophus::SE3f(), true);

        const Shares shares = Compare(mask, onBox);
        mostWrong = std::max(mostWrong, shares.wrong);
        if (time > 1.5 && time < stopTime)
            leastFound = std::min(leastFound, shares.found);
        if (time > stopTime + 4.0)
        {
            foundAfterStop = shares.found;
            remainsReleased = remainsReleased && shares.found < 0.1f;
        }
    }

    bool passed = Report("moving box is marked", leastFound > 0.9f, leastFound);
    passed &= Report("room behind the box stays unmarked", mostWrong < 0.02f, mostWrong);
    passed &= Report("box that stopped is released", remainsReleased, foundAfterStop);
    return passed;
}

// The box comes so close that it hides the room, and tracking is lost.
bool MarkIsKeptWithoutPose(const Scene& scene)
{
    DepthMotionCheck check(kCameraMatrix, kDistortion, kImageSize, DepthMotionOptions());
    float found = 0.f;
    for (int i = 0; i < 150; ++i)
    {
        const double time = i * kFrameSeconds;
        const bool tracked = time < 2.5;
        Box box = BoxAt(std::max(-0.4, 2.0 - 1.2 * time), 0.5f);
        box.low.y() = -1.f;
        box.high.y() = 1.f;
        cv::Mat depth;
        cv::Mat onBox;
        scene.Draw(Sophus::SE3f(), &box, depth, onBox);
        const cv::Mat mask = check.FindMoving(depth, time, Sophus::SE3f(), tracked);
        check.Update(Sophus::SE3f(), tracked);
        found = Compare(mask, onBox).found;
    }
    return Report("mark is kept while the pose is unknown", found > 0.9f, found);
}

// The map is corrected between two images: nothing may be marked.
bool MapCorrectionKeepsRoom(const Scene& scene)
{
    DepthMotionCheck check(kCameraMatrix, kDistortion, kImageSize, DepthMotionOptions());
    const Sophus::SE3f newFromOld(Sophus::SO3f::rotY(0.4f), Eigen::Vector3f(1.f, 0.f, -2.f));
    Sophus::SE3f cameraToWorld;
    cv::Mat depth;
    cv::Mat onBox;
    scene.Draw(cameraToWorld, nullptr, depth, onBox);

    float worst = 0.f;
    for (int i = 0; i < 40; ++i)
    {
        if (i == 20)
        {
            check.MoveWorld(newFromOld);
            cameraToWorld = newFromOld;
        }
        const cv::Mat mask = check.FindMoving(depth, i * kFrameSeconds, cameraToWorld.inverse(), true);
        check.Update(cameraToWorld.inverse(), true);
        worst = std::max(worst, Compare(mask, onBox).wrong);
    }
    return Report("map correction keeps the room", worst < 0.01f, worst);
}

}  // namespace

int main()
{
    const Scene scene;
    const std::vector<std::function<bool(const Scene&)>> tests = {
        StaticRoomStaysUnmarked, MovingBoxIsMarkedUntilItStops, MarkIsKeptWithoutPose, MapCorrectionKeepsRoom};

    bool passed = true;
    for (const auto& test : tests)
        passed = test(scene) && passed;
    return passed ? 0 : 1;
}
