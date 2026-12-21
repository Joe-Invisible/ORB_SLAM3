// LocalMapping::WindowedInertialRefinement: runs the windowed visual-inertial
// BA (WindowedInertialBA.h) on the newest keyframes of the map and applies the
// result to the whole map.

#include "LocalMapping.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <map>
#include <set>
#include <vector>

#include "Atlas.h"
#include "KeyFrame.h"
#include "MapPoint.h"
#include "Tracking.h"
#include "WindowedBAFile.h"
#include "WindowedInertialBA.h"

using namespace std;

namespace ORB_SLAM3
{
namespace
{

const size_t kMinKeyFrames = 10;
const size_t kMinObservationsPerPoint = 2;

// A correction outside this range is treated as a failed estimate.
const double kMinScale = 0.1;
const double kMaxScale = 10.0;

struct Window
{
    vector<KeyFrame*> vpKFs; // temporally ordered
    vector<MapPoint*> vpMPs;

    vector<WindowedBAKeyFrame> keyFrames;
    vector<Eigen::Vector3d> points;
    vector<WindowedBAObservation> observations;
};

// The newest keyframes connected by IMU measurements, oldest first.
vector<KeyFrame*> NewestKeyFrames(KeyFrame* pNewestKF, size_t maxKeyFrames)
{
    Map* pMap = pNewestKF->GetMap();
    vector<KeyFrame*> vpKFs;

    for(KeyFrame* pKF = pNewestKF; pKF && vpKFs.size() < maxKeyFrames; pKF = pKF->mPrevKF)
    {
        if(pKF->isBad() || !pKF->bImu || pKF->GetMap() != pMap)
            break;

        vpKFs.push_back(pKF);

        // The link to the previous keyframe needs its IMU measurements.
        if(!pKF->mpImuPreintegrated)
            break;
    }

    reverse(vpKFs.begin(), vpKFs.end());
    return vpKFs;
}

void AddKeyFrames(Window& window)
{
    for(size_t i = 0; i < window.vpKFs.size(); ++i)
    {
        KeyFrame* pKF = window.vpKFs[i];

        WindowedBAKeyFrame keyFrame;
        keyFrame.pose = ImuCamPose(pKF);
        keyFrame.velocity = pKF->GetVelocity().cast<double>();
        keyFrame.gyroBias = pKF->GetGyroBias().cast<double>();
        keyFrame.accBias = pKF->GetAccBias().cast<double>();
        if(i > 0)
            keyFrame.fromPrevious = pKF->mpImuPreintegrated;
        window.keyFrames.push_back(keyFrame);
    }
}

// Adds the points seen by at least two keyframes of the window. Observations
// from older keyframes are left out: their poses are not part of the window,
// and holding them fixed would tie the window to the shape of the old map.
void AddPoints(Window& window)
{
    map<MapPoint*, vector<WindowedBAObservation>> observationsOfPoint;
    for(size_t i = 0; i < window.vpKFs.size(); ++i)
    {
        KeyFrame* pKF = window.vpKFs[i];
        const vector<MapPoint*> vpMatches = pKF->GetMapPointMatches();
        for(size_t j = 0; j < vpMatches.size(); ++j)
        {
            MapPoint* pMP = vpMatches[j];
            if(!pMP || pMP->isBad())
                continue;

            const cv::KeyPoint& keyPoint = pKF->mvKeysUn[j];
            WindowedBAObservation observation;
            observation.keyFrame = static_cast<int>(i);
            observation.pixel = Eigen::Vector2d(keyPoint.pt.x, keyPoint.pt.y);
            observation.inverseSigma2 = pKF->mvInvLevelSigma2[keyPoint.octave];
            observationsOfPoint[pMP].push_back(observation);
        }
    }

    for(auto& entry : observationsOfPoint)
    {
        if(entry.second.size() < kMinObservationsPerPoint)
            continue;

        const int pointIndex = static_cast<int>(window.points.size());
        window.vpMPs.push_back(entry.first);
        window.points.push_back(entry.first->GetWorldPos().cast<double>());
        for(WindowedBAObservation& observation : entry.second)
        {
            observation.point = pointIndex;
            window.observations.push_back(observation);
        }
    }
}

// Writes the optimized window into the map, still in the visual frame.
void WriteWindow(const Window& window)
{
    map<KeyFrame*, Sophus::SE3f> previousTcw;
    for(size_t i = 0; i < window.vpKFs.size(); ++i)
    {
        KeyFrame* pKF = window.vpKFs[i];
        const WindowedBAKeyFrame& keyFrame = window.keyFrames[i];
        previousTcw[pKF] = pKF->GetPose();

        const Eigen::Quaternionf qcw(keyFrame.pose.Rcw[0].cast<float>());
        pKF->SetPose(Sophus::SE3f(qcw.normalized(), keyFrame.pose.tcw[0].cast<float>()));
        pKF->SetVelocity(keyFrame.velocity.cast<float>());

        // As in upstream, only a large gyroscope change needs the IMU
        // measurements to be integrated again.
        const Eigen::Vector3f gyroChange = pKF->GetGyroBias() - keyFrame.gyroBias.cast<float>();
        pKF->SetNewBias(IMU::Bias(keyFrame.accBias.x(), keyFrame.accBias.y(), keyFrame.accBias.z(),
                                  keyFrame.gyroBias.x(), keyFrame.gyroBias.y(), keyFrame.gyroBias.z()));
        if(gyroChange.norm() > 0.01f && pKF->mpImuPreintegrated)
            pKF->mpImuPreintegrated->Reintegrate();
    }

    set<MapPoint*> sOptimized;
    for(size_t i = 0; i < window.vpMPs.size(); ++i)
    {
        sOptimized.insert(window.vpMPs[i]);
        if(!window.vpMPs[i]->isBad())
            window.vpMPs[i]->SetWorldPos(window.points[i].cast<float>());
    }

    // Points left out of the optimization move with their reference keyframe.
    for(KeyFrame* pKF : window.vpKFs)
    {
        const Sophus::SE3f correction = pKF->GetPoseInverse() * previousTcw[pKF];
        for(MapPoint* pMP : pKF->GetMapPointMatches())
        {
            if(!pMP || pMP->isBad() || pMP->GetReferenceKeyFrame() != pKF || sOptimized.count(pMP))
                continue;
            pMP->SetWorldPos(correction * pMP->GetWorldPos());
        }
    }
}

// Saves the window for project/apps/windowed_ba_offline.
void ExportWindow(const Window& window, const string& directory)
{
    WindowedBAFile file;
    for(KeyFrame* pKF : window.vpKFs)
        file.timestamps.push_back(pKF->mTimeStamp);
    file.keyFrames = window.keyFrames;
    file.points = window.points;
    file.observations = window.observations;

    char name[64];
    snprintf(name, sizeof(name), "/window_%08.3f.bin", file.timestamps.back());
    try
    {
        SaveWindowedBAFile(directory + name, file);
    }
    catch(const exception& error)
    {
        cout << "[IMU WINDOW BA] export failed: " << error.what() << endl;
    }
}

double AngleDegrees(const Eigen::Matrix3d& rotation)
{
    return Eigen::AngleAxisd(rotation).angle() * 180.0 / M_PI;
}

} // namespace

void LocalMapping::WindowedInertialRefinement()
{
    const int mode = mpTracker->WindowedBAMode();
    if(mode == Tracking::WINDOWED_BA_OFF || mTinit < mfNextWindowedBA)
        return;

    Map* pMap = mpCurrentKeyFrame->GetMap();
    if(!pMap->isImuInitialized() || !pMap->GetIniertialBA1())
        return;
    if(!IsTrackingMap(pMap) || mpTracker->mState != Tracking::OK)
        return;

    const chrono::steady_clock::time_point t0 = chrono::steady_clock::now();

    Window window;
    window.vpKFs = NewestKeyFrames(mpCurrentKeyFrame, mpTracker->WindowedBAKeyFrames());
    if(window.vpKFs.size() < kMinKeyFrames)
        return;
    AddKeyFrames(window);
    AddPoints(window);
    if(!mpTracker->WindowedBAExportDirectory().empty())
        ExportWindow(window, mpTracker->WindowedBAExportDirectory());

    const WindowedBAResult result =
        SolveWindowedInertialBA(window.keyFrames, window.points, window.observations, WindowedBAOptions());

    const chrono::steady_clock::time_point t1 = chrono::steady_clock::now();

    // Tracking holds this mutex while it processes a frame, so it can neither
    // use the map nor insert keyframes until the correction is complete.
    unique_lock<mutex> lock(pMap->mMutexMapUpdate);

    const bool bInterrupted = RefinementInterrupted(pMap);
    const bool bValid = result.valid && result.finalCost <= result.initialCost &&
                        result.scale > kMinScale && result.scale < kMaxScale;
    const bool bApply = mode == Tracking::WINDOWED_BA_APPLY && bValid && !bInterrupted;

    cout << "[IMU WINDOW BA] t=" << mpCurrentKeyFrame->mTimeStamp
         << " mTinit=" << mTinit
         << " KFs=" << window.vpKFs.size()
         << " span=" << window.vpKFs.back()->mTimeStamp - window.vpKFs.front()->mTimeStamp
         << " points=" << window.points.size()
         << " obs=" << window.observations.size()
         << " scale=" << result.scale
         << " rel_sigma=" << result.relativeScaleSigma
         << " imu_chi2=" << result.imuChi2PerComponent
         << " gravity_deg=" << AngleDegrees(result.Rwg)
         << " ba=[" << window.keyFrames.back().accBias.transpose() << "]"
         << " cost=" << result.initialCost << "->" << result.finalCost
         << " ms=" << chrono::duration<double, milli>(t1 - t0).count()
         << (bInterrupted ? " -> interrupted" : (!bValid ? " -> invalid" : (bApply ? " -> apply" : " -> log only")))
         << endl;

    // An interrupted refinement is tried again at the next keyframe.
    if(!bInterrupted)
        mfNextWindowedBA = mTinit + mpTracker->WindowedBAInterval();
    if(!bApply)
        return;

    // 1. The window, in the visual frame. Its first keyframe is unchanged, so
    //    the older part of the map stays attached to it.
    KeyFrame* pLastKF = window.vpKFs.back();
    const Sophus::SE3f previousTwc = pLastKF->GetPoseInverse();
    WriteWindow(window);

    // 2. Keyframes queued meanwhile move rigidly with the newest one.
    const Sophus::SE3f correction = previousTwc * pLastKF->GetPose(); // new world to old world
    while(CheckNewKeyFramesOfMap(pMap))
    {
        ProcessNewKeyFrame();
        mpCurrentKeyFrame->SetPose(mpCurrentKeyFrame->GetPose() * correction);
        mpCurrentKeyFrame->SetVelocity(correction.rotationMatrix().transpose() * mpCurrentKeyFrame->GetVelocity());
        mpCurrentKeyFrame->SetNewBias(pLastKF->GetImuBias());
        if(mpCurrentKeyFrame->mpImuPreintegrated)
            mpCurrentKeyFrame->mpImuPreintegrated->Reintegrate();
    }

    // 3. The whole map, from the visual to the metric gravity-aligned frame.
    const Sophus::SE3f Tgw(result.Rwg.cast<float>().transpose(), Eigen::Vector3f::Zero());
    pMap->ApplyScaledRotation(Tgw, result.scale, true);
    mpTracker->UpdateFrameIMU(result.scale, mpCurrentKeyFrame->GetImuBias(), mpCurrentKeyFrame);

    pMap->IncreaseChangeIndex();
}

} // namespace ORB_SLAM3
