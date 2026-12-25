// Checks IMU preintegration over time without IMU data: the time is counted,
// the uncertainty follows the gap noise, and the gap survives reintegration,
// merging, copying and saving.

#include <cmath>
#include <iostream>
#include <memory>
#include <sstream>

#include <boost/archive/binary_iarchive.hpp>
#include <boost/archive/binary_oarchive.hpp>

#include "ImuTypes.h"

using ORB_SLAM3::IMU::Bias;
using ORB_SLAM3::IMU::Calib;
using ORB_SLAM3::IMU::Preintegrated;

namespace
{

const float kSamplePeriod = 0.01f;
const float kFramePeriod = 0.1f;
const int kGapFrames = 16;

const Eigen::Vector3f kAcc(0.3f, -0.2f, 9.8f);
const Eigen::Vector3f kGyro(0.01f, 0.02f, -0.08f);

Calib KittiLikeCalib()
{
    return Calib(Sophus::SE3f(), 2.0e-3f, 6.0e-2f, 2.0e-6f, 2.0e-5f);
}

void AddSamples(Preintegrated& preintegrated, int count)
{
    for(int i = 0; i < count; ++i)
        preintegrated.IntegrateNewMeasurement(kAcc, kGyro, kSamplePeriod);
}

void AddGap(Preintegrated& preintegrated)
{
    for(int i = 0; i < kGapFrames; ++i)
        preintegrated.IntegrateNewMeasurement(kAcc, kGyro, kFramePeriod, false);
}

float VelocitySigma(const Preintegrated& preintegrated)
{
    return std::sqrt(preintegrated.C(3, 3));
}

bool IsSame(const Preintegrated& a, const Preintegrated& b)
{
    return std::abs(a.dT - b.dT) < 1e-5f &&
           (a.dV - b.dV).norm() < 1e-4f &&
           (a.C - b.C).norm() < 1e-4f * a.C.norm();
}

bool TimeIsCounted()
{
    Preintegrated preintegrated(Bias(), KittiLikeCalib());
    AddSamples(preintegrated, 10);
    AddGap(preintegrated);
    return std::abs(preintegrated.dT - 1.7f) < 1e-4f;
}

// No rotation and no acceleration, so that the tilt adds nothing to the velocity.
bool UncertaintyFollowsGapNoise()
{
    Preintegrated gap(Bias(), KittiLikeCalib());
    for(int i = 0; i < kGapFrames; ++i)
        gap.IntegrateNewMeasurement(Eigen::Vector3f::Zero(), Eigen::Vector3f::Zero(), kFramePeriod, false);

    const float duration = kGapFrames * kFramePeriod;
    const float expectedVelocity = ORB_SLAM3::IMU::GAP_NOISE_ACC * std::sqrt(duration);
    const float expectedRotation = ORB_SLAM3::IMU::GAP_NOISE_GYRO * std::sqrt(duration);
    return std::abs(VelocitySigma(gap) - expectedVelocity) < 1e-3f &&
           std::abs(std::sqrt(gap.C(0, 0)) - expectedRotation) < 1e-3f;
}

bool GapSurvivesReintegration()
{
    Preintegrated preintegrated(Bias(), KittiLikeCalib());
    AddGap(preintegrated);
    Preintegrated original(&preintegrated);
    preintegrated.Reintegrate();
    return IsSame(original, preintegrated);
}

bool GapSurvivesMerge()
{
    Preintegrated first(Bias(), KittiLikeCalib());
    AddGap(first);
    Preintegrated second(Bias(), KittiLikeCalib());
    AddSamples(second, 10);
    second.MergePrevious(&first);

    Preintegrated expected(Bias(), KittiLikeCalib());
    AddGap(expected);
    AddSamples(expected, 10);
    return IsSame(expected, second);
}

bool GapSurvivesCopyAndSaving()
{
    Preintegrated original(Bias(), KittiLikeCalib());
    AddSamples(original, 10);
    AddGap(original);

    Preintegrated copy;
    copy.CopyFrom(&original);
    copy.Reintegrate();

    std::stringstream file;
    {
        boost::archive::binary_oarchive archive(file);
        const Preintegrated& saved = original;
        archive << saved;
    }
    Preintegrated loaded;
    {
        boost::archive::binary_iarchive archive(file);
        archive >> loaded;
    }
    loaded.Reintegrate();
    return IsSame(original, copy) && IsSame(original, loaded);
}

bool Report(const char* name, bool passed)
{
    std::cout << (passed ? "PASS " : "FAIL ") << name << std::endl;
    return passed;
}

} // namespace

int main()
{
    bool passed = true;
    passed &= Report("time without data is counted", TimeIsCounted());
    passed &= Report("uncertainty follows the gap noise", UncertaintyFollowsGapNoise());
    passed &= Report("gap survives reintegration", GapSurvivesReintegration());
    passed &= Report("gap survives merging", GapSurvivesMerge());
    passed &= Report("gap survives copying and saving", GapSurvivesCopyAndSaving());
    return passed ? 0 : 1;
}
