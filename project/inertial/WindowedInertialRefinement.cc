// LocalMapping::WindowedInertialRefinement: runs the windowed visual-inertial
// BA (WindowedInertialBA.h) on the newest keyframes of the map and applies the
// result. The scale correction goes to the whole map or, in mode
// WINDOWED_BA_APPLY_WINDOW, only to the window: the scale of a monocular map
// drifts, so a factor measured on the newest part is wrong for older parts.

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
#include "WindowedBAWindow.h"
#include "WindowedInertialBA.h"

using namespace std;

namespace ORB_SLAM3
{
namespace
{

const size_t kMinKeyFrames = 10;

// A correction outside this range is treated as a failed estimate.
const double kMinScale = 0.1;
const double kMaxScale = 10.0;

// Largest share of points in the newer half of the window that older keyframes
// may also see when only the window is rescaled, see OlderMapShare.
const double kMaxOlderMapShare = 0.2;

using Window = WindowedBAWindow;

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

// Share of the points seen by the newer half of the window that keyframes from
// before the window see as well. Driving on, the window touches the older map
// only at its beginning and the share is small. In a place mapped before it is
// large, and rescaling the window alone would tear the map apart.
double OlderMapShare(const Window& window)
{
    const long unsigned int firstId = window.vpKFs.front()->mnId;

    set<MapPoint*> sPoints;
    for(size_t i = window.vpKFs.size() / 2; i < window.vpKFs.size(); ++i)
    {
        for(MapPoint* pMP : window.vpKFs[i]->GetMapPointMatches())
        {
            if(pMP && !pMP->isBad())
                sPoints.insert(pMP);
        }
    }
    if(sPoints.empty())
        return 1.0;

    size_t seenBefore = 0;
    for(MapPoint* pMP : sPoints)
    {
        for(const auto& observation : pMP->GetObservations())
        {
            if(observation.first->mnId < firstId)
            {
                ++seenBefore;
                break;
            }
        }
    }
    return static_cast<double>(seenBefore) / sPoints.size();
}

// Rescales the given keyframes and their points about the camera center of the
// first keyframe, which stays where it is. Keyframes hold camera and points in
// the map frame, whose z axis is vertical, so no rotation is needed.
void ScaleAboutFirstKeyFrame(const vector<KeyFrame*>& vpKFs, const vector<MapPoint*>& vpWindowMPs, float scale)
{
    const Eigen::Vector3f center = vpKFs.front()->GetCameraCenter();
    const set<KeyFrame*> sKFs(vpKFs.begin(), vpKFs.end());

    // The optimized points, and the others that belong to these keyframes.
    set<MapPoint*> sPoints(vpWindowMPs.begin(), vpWindowMPs.end());
    for(KeyFrame* pKF : vpKFs)
    {
        for(MapPoint* pMP : pKF->GetMapPointMatches())
        {
            if(pMP && sKFs.count(pMP->GetReferenceKeyFrame()))
                sPoints.insert(pMP);
        }
    }

    for(KeyFrame* pKF : vpKFs)
    {
        Sophus::SE3f Twc = pKF->GetPoseInverse();
        Twc.translation() = center + scale * (Twc.translation() - center);
        pKF->SetPose(Twc.inverse());
        pKF->SetVelocity(scale * pKF->GetVelocity());
    }

    for(MapPoint* pMP : sPoints)
    {
        if(pMP->isBad())
            continue;
        pMP->SetWorldPos(center + scale * (pMP->GetWorldPos() - center));
        pMP->UpdateNormalAndDepth();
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
    AddWindowKeyFrames(window);
    AddWindowPoints(window);
    if(!mpTracker->WindowedBAExportDirectory().empty())
        ExportWindow(window, mpTracker->WindowedBAExportDirectory());

    WindowedBAOptions options;
    // A window with its own gravity direction could not be joined to the rest
    // of the map, so the window-only correction always holds gravity.
    const bool bWindowOnly = mode == Tracking::WINDOWED_BA_APPLY_WINDOW;
    options.fixGravity = mpTracker->WindowedBAFixGravity() || bWindowOnly;
    const WindowedBAResult result =
        SolveWindowedInertialBA(window.keyFrames, window.points, window.observations, options);

    const double olderMapShare = OlderMapShare(window);

    const chrono::steady_clock::time_point t1 = chrono::steady_clock::now();

    // Tracking holds this mutex while it processes a frame, so it can neither
    // use the map nor insert keyframes until the correction is complete.
    unique_lock<mutex> lock(pMap->mMutexMapUpdate);

    const bool bInterrupted = RefinementInterrupted(pMap);
    const bool bValid = result.valid && result.finalCost <= result.initialCost &&
                        result.scale > kMinScale && result.scale < kMaxScale;
    const bool bTied = bWindowOnly && olderMapShare > kMaxOlderMapShare;
    const bool bApply = mode != Tracking::WINDOWED_BA_LOG && bValid && !bInterrupted && !bTied;

    string outcome = "log only";
    if(bInterrupted)
        outcome = "interrupted";
    else if(!bValid)
        outcome = "invalid";
    else if(bTied)
        outcome = "not applied, window is tied to the older map";
    else if(bApply)
        outcome = bWindowOnly ? "apply to window" : "apply";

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
         << " older_map_share=" << olderMapShare
         << " -> " << outcome << endl;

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
    vector<KeyFrame*> vpCorrectedKFs = window.vpKFs;
    while(CheckNewKeyFramesOfMap(pMap))
    {
        ProcessNewKeyFrame();
        mpCurrentKeyFrame->SetPose(mpCurrentKeyFrame->GetPose() * correction);
        mpCurrentKeyFrame->SetVelocity(correction.rotationMatrix().transpose() * mpCurrentKeyFrame->GetVelocity());
        mpCurrentKeyFrame->SetNewBias(pLastKF->GetImuBias());
        if(mpCurrentKeyFrame->mpImuPreintegrated)
            mpCurrentKeyFrame->mpImuPreintegrated->Reintegrate();
        vpCorrectedKFs.push_back(mpCurrentKeyFrame);
    }

    // 3. From the visual to the metric scale: either the window and the newer
    //    keyframes, or the whole map, which also turns to the new gravity.
    if(bWindowOnly)
    {
        ScaleAboutFirstKeyFrame(vpCorrectedKFs, window.vpMPs, result.scale);
        const set<KeyFrame*> sCorrectedKFs(vpCorrectedKFs.begin(), vpCorrectedKFs.end());
        mpTracker->UpdateFrameIMU(result.scale, mpCurrentKeyFrame->GetImuBias(), mpCurrentKeyFrame, &sCorrectedKFs);
    }
    else
    {
        const Sophus::SE3f Tgw(result.Rwg.cast<float>().transpose(), Eigen::Vector3f::Zero());
        pMap->ApplyScaledRotation(Tgw, result.scale, true);
        mpTracker->UpdateFrameIMU(result.scale, mpCurrentKeyFrame->GetImuBias(), mpCurrentKeyFrame);
    }

    pMap->IncreaseChangeIndex();
}

} // namespace ORB_SLAM3
