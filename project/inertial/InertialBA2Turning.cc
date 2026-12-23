// Project option (IMU.VIBA2MinTurning): postpones the second inertial BA until
// the camera has turned enough.
//
// The second inertial BA (VIBA 2) drops the zero-mean priors on the IMU
// biases. An accelerometer bias is fixed to the body, while an error of the
// map's gravity direction is fixed to the world. Only turning tells the two
// apart: on a straight road the BA can explain one by the other and leave the
// map tilted.

#include "LocalMapping.h"
#include "Tracking.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

namespace ORB_SLAM3
{
namespace
{

// Largest angle, in degrees, between the orientations of any two inertial
// keyframes of the temporal chain that ends at pNewest. Swaying back and forth
// does not add up, unlike with the integrated turning rate.
float LargestTurningDegrees(KeyFrame* pNewest)
{
    std::vector<Eigen::Matrix3f> rotations;
    for(KeyFrame* pKF = pNewest; pKF; pKF = pKF->mPrevKF)
    {
        if(pKF->bImu)
            rotations.push_back(pKF->GetImuRotation());
    }

    // The trace of a relative rotation is 1 + 2 cos(angle), so the smallest
    // trace belongs to the largest angle.
    float minTrace = 3.f;
    for(size_t i = 0; i < rotations.size(); ++i)
    {
        for(size_t j = i + 1; j < rotations.size(); ++j)
        {
            const float trace = rotations[i].cwiseProduct(rotations[j]).sum();
            minTrace = std::min(minTrace, trace);
        }
    }

    const float cosine = std::max(-1.f, std::min(1.f, 0.5f * (minTrace - 1.f)));
    return std::acos(cosine) * 180.f / static_cast<float>(M_PI);
}

} // namespace

bool LocalMapping::WaitsForTurningBeforeBA2()
{
    const float minTurning = mpTracker->Viba2MinTurning();
    Map* pMap = mpCurrentKeyFrame->GetMap();

    const bool bBA2Pending = pMap->isImuInitialized() && pMap->GetIniertialBA1() && !pMap->GetIniertialBA2();
    if(minTurning <= 0.f || !bBA2Pending)
        return false;

    const float turning = LargestTurningDegrees(mpCurrentKeyFrame);
    if(turning < minTurning)
        return true;

    // Upstream's time condition still applies; report the first pass only
    // when VIBA 2 follows.
    if(mTinit > 15.f)
    {
        std::cout << "[VIBA 2 TURNING] t=" << mpCurrentKeyFrame->mTimeStamp
                  << " mTinit=" << mTinit
                  << " turning=" << turning << " deg"
                  << " threshold=" << minTurning << " deg" << std::endl;
    }
    return false;
}

} // namespace ORB_SLAM3
