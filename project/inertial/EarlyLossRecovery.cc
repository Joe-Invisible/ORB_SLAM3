// Project option IMU.KeepMapOnEarlyLoss: recovery from a tracking failure
// before the second inertial BA (VIBA 2).
//
// Upstream resets the whole map when tracking fails while the IMU is not
// initialized or was initialized recently (Tracking::Track). One wrong first
// IMU estimate can then cost the map: on KITTI 06 the first estimate often
// collapses the scale, tracking fails within a few frames, and the map is
// deleted.
//
// With the option on, Tracking keeps a map of at least
// Tracking::kMinKeyFramesToKeep keyframes. If the map was IMU-initialized,
// the initialization is undone here: the map is again a visual map whose IMU
// state is unknown, and Local Mapping initializes it again at a later
// keyframe, as it does for a new map. Tracking relocalizes visually in the
// meantime.
//
// What is undone: the map's IMU and inertial BA flags, the keyframe biases
// (set to zero, with the preintegrations recomputed) and velocities, and
// Local Mapping's initialization timer. What is kept: the keyframe poses
// and points, including the scale and gravity rotation the initialization
// applied, and any change its inertial BA made to their shape. The visual
// terms do not depend on the scale, and the next initialization estimates
// scale and gravity again from this map.

#include "LocalMapping.h"

#include <unistd.h>

#include <iostream>
#include <mutex>

#include "Atlas.h"
#include "KeyFrame.h"
#include "Map.h"
#include "Tracking.h"

using namespace std;

namespace ORB_SLAM3
{

namespace
{

// Clears the IMU state of one keyframe. Call with the map update mutex held.
void ClearImuState(KeyFrame* pKF)
{
    pKF->bImu = false;
    pKF->SetVelocity(Eigen::Vector3f::Zero());
    pKF->SetNewBias(IMU::Bias());
    if(pKF->mpImuPreintegrated)
        pKF->mpImuPreintegrated->Reintegrate();
}

} // namespace

void LocalMapping::RequestImuRollback(Map* pMap)
{
    {
        unique_lock<mutex> lock(mMutexReset);
        mbImuRollbackRequested = true;
        mpMapToRollBack = pMap;
    }

    while(true)
    {
        {
            unique_lock<mutex> lock(mMutexReset);
            if(!mbImuRollbackRequested)
                break;
        }
        usleep(3000);
    }
}

void LocalMapping::RollBackImuIfRequested()
{
    Map* pMap = nullptr;
    {
        unique_lock<mutex> lock(mMutexReset);
        if(!mbImuRollbackRequested)
            return;
        pMap = mpMapToRollBack;
    }
    DiscardWindowedBA();

    int numKeyFrames = 0;
    {
        unique_lock<mutex> lock(pMap->mMutexMapUpdate);

        for(KeyFrame* pKF : pMap->GetAllKeyFrames())
        {
            if(pKF->isBad())
                continue;
            ClearImuState(pKF);
            ++numKeyFrames;
        }

        // Keyframes queued for Local Mapping are not in the map yet.
        {
            unique_lock<mutex> lockNewKFs(mMutexNewKFs);
            for(KeyFrame* pKF : mlNewKeyFrames)
            {
                if(pKF->GetMap() == pMap)
                    ClearImuState(pKF);
            }
        }

        pMap->ResetImuInitialization();
        pMap->IncreaseChangeIndex();
    }

    // Initialization state of Local Mapping, as after a map reset.
    mTinit = 0.f;
    mbNotBA1 = true;
    mbNotBA2 = true;
    bInitializing = false;

    cout << "[IMU ROLLBACK] KFs=" << numKeyFrames << " -> IMU initialization undone" << endl;

    {
        unique_lock<mutex> lock(mMutexReset);
        mbImuRollbackRequested = false;
        mpMapToRollBack = nullptr;
    }
}

void Tracking::RollBackImuInitialization(Map* pMap)
{
    if(!pMap || !pMap->isImuInitialized())
        return;

    mpLocalMapper->RequestImuRollback(pMap);

    // Biases the tracking thread holds: the last bias, the frames, and the
    // preintegration since the last keyframe.
    mLastBias = IMU::Bias();
    mLastFrame.SetNewBias(mLastBias);
    mCurrentFrame.SetNewBias(mLastBias);
    if(mpImuPreintegratedFromLastKF)
    {
        mpImuPreintegratedFromLastKF->SetNewBias(mLastBias);
        mpImuPreintegratedFromLastKF->Reintegrate();
    }
}

} // namespace ORB_SLAM3
