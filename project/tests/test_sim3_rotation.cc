// Checks the rotation that Sim3Solver computes from three point pairs.
//
// Two kinds of pairs used to give a division by zero, and Sophus then aborted
// the program:
// - pairs without any rotation between them;
// - one point that is drawn three times. ORB-SLAM3 can attach a map point to
//   several features of a keyframe, so this happens in real recordings.

#include <cmath>
#include <iostream>
#include <string>

#include <Eigen/Core>

#include "KeyFrame.h"
#include "Sim3Solver.h"
#include "sophus/so3.hpp"

namespace
{

const float kTolerance = 1e-4f;

// Gives access to the closed-form solution. No matches are needed for it.
class SolverAccess : public ORB_SLAM3::Sim3Solver
{
public:
    SolverAccess(ORB_SLAM3::KeyFrame* keyFrame1, ORB_SLAM3::KeyFrame* keyFrame2)
        : Sim3Solver(keyFrame1, keyFrame2, std::vector<ORB_SLAM3::MapPoint*>(), true)
    {
    }

    Eigen::Matrix4f Solve(Eigen::Matrix3f points1, Eigen::Matrix3f points2)
    {
        ComputeSim3(points1, points2);
        return mT12i;
    }
};

// Moves three points by a known transformation and asks for it back.
bool RecoversTransformation(const std::string& name,
                            const Eigen::Vector3f& axisAngle,
                            const Eigen::Vector3f& translation)
{
    Eigen::Matrix3f points2;
    points2 << 1.0f,  2.0f, 0.5f,
               0.3f, -1.0f, 0.7f,
               3.0f,  4.0f, 2.5f;

    const Eigen::Matrix3f rotation = Sophus::SO3f::exp(axisAngle).matrix();
    const Eigen::Matrix3f points1 = (rotation * points2).colwise() + translation;

    ORB_SLAM3::KeyFrame keyFrame1;
    ORB_SLAM3::KeyFrame keyFrame2;
    SolverAccess solver(&keyFrame1, &keyFrame2);
    const Eigen::Matrix4f estimate = solver.Solve(points1, points2);

    const float rotationError = (estimate.topLeftCorner<3, 3>() - rotation).norm();
    const float translationError = (estimate.topRightCorner<3, 1>() - translation).norm();

    // Written so that NaN also counts as a failure.
    const bool passed = rotationError < kTolerance && translationError < 10 * kTolerance;

    std::cout << (passed ? "ok   " : "FAIL ") << name
              << ": rotation error " << rotationError
              << ", translation error " << translationError << std::endl;
    return passed;
}

// A sample recorded on OpenLORIS cafe1-2: the first keyframe shows the same map
// point three times. No rotation can be computed, but the result must be valid.
bool SurvivesRepeatedPoint()
{
    const Eigen::Vector3f repeatedPoint(-0.0414013863f, 0.0777121559f, 1.02788043f);

    Eigen::Matrix3f points1;
    points1 << repeatedPoint, repeatedPoint, repeatedPoint;

    Eigen::Matrix3f points2;
    points2 << 1.00203907f,    2.63391781f,    2.84788752f,
               0.314531416f,  -0.0314133763f, -0.0701530725f,
               3.4262085f,     4.67718792f,    4.44818687f;

    ORB_SLAM3::KeyFrame keyFrame1;
    ORB_SLAM3::KeyFrame keyFrame2;
    SolverAccess solver(&keyFrame1, &keyFrame2);
    const Eigen::Matrix4f estimate = solver.Solve(points1, points2);

    const bool passed = estimate.allFinite();
    std::cout << (passed ? "ok   " : "FAIL ") << "repeated point" << std::endl;
    return passed;
}

} // namespace

int main()
{
    const Eigen::Vector3f noRotation = Eigen::Vector3f::Zero();
    const Eigen::Vector3f noTranslation = Eigen::Vector3f::Zero();

    bool passed = true;
    passed &= RecoversTransformation("rotation and translation",
                                     Eigen::Vector3f(0.1f, -0.2f, 0.05f),
                                     Eigen::Vector3f(0.5f, -0.1f, 0.2f));
    passed &= RecoversTransformation("large rotation",
                                     Eigen::Vector3f(0.0f, 2.5f, 0.0f), noTranslation);
    passed &= RecoversTransformation("identical points", noRotation, noTranslation);
    passed &= RecoversTransformation("translation only", noRotation,
                                     Eigen::Vector3f(0.5f, 0.25f, -1.0f));
    passed &= SurvivesRepeatedPoint();

    return passed ? 0 : 1;
}
