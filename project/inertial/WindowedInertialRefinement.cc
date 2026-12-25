// LocalMapping::WindowedInertialRefinement: runs the windowed visual-inertial
// BA (WindowedInertialBA.h) on the newest keyframes of the map and applies the
// result. The scale correction goes to the whole map or, in mode
// WINDOWED_BA_APPLY_WINDOW, only to the window: the scale of a monocular map
// drifts, so a factor measured on the newest part is wrong for older parts.
//
// The solver takes about a second. It runs in its own thread on copies, so that
// Local Mapping goes on creating points. By the time it is done, local BA has
// moved the window a little and new keyframes have followed it. The result is
// therefore applied as a change relative to the copied state.

#include "LocalMapping.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <future>
#include <map>
#include <memory>
#include <set>
#include <utility>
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

Sophus::SE3f CameraFromWorld(const WindowedBAKeyFrame& keyFrame)
{
    const Eigen::Quaternionf qcw(keyFrame.pose.Rcw[0].cast<float>());
    return Sophus::SE3f(qcw.normalized(), keyFrame.pose.tcw[0].cast<float>());
}

// Moves a keyframe by the change the BA made to a keyframe of the window: the
// same keyframe or, for keyframes newer than the window, its last one. Returns
// the motion, from the old to the new world position.
Sophus::SE3f CorrectKeyFrame(KeyFrame* pKF, const WindowedBAKeyFrame& before, const WindowedBAKeyFrame& after)
{
    const Sophus::SE3f motion = CameraFromWorld(after).inverse() * CameraFromWorld(before);
    pKF->SetPose(pKF->GetPose() * motion.inverse());

    const Eigen::Vector3f velocityChange = pKF->GetVelocity() - before.velocity.cast<float>();
    pKF->SetVelocity(after.velocity.cast<float>() + motion.rotationMatrix() * velocityChange);

    const Eigen::Vector3f gyroChange = (after.gyroBias - before.gyroBias).cast<float>();
    const Eigen::Vector3f gyroBias = pKF->GetGyroBias() + gyroChange;
    const Eigen::Vector3f accBias = pKF->GetAccBias() + (after.accBias - before.accBias).cast<float>();
    pKF->SetNewBias(IMU::Bias(accBias.x(), accBias.y(), accBias.z(), gyroBias.x(), gyroBias.y(), gyroBias.z()));

    // As in upstream, only a large gyroscope change needs the IMU
    // measurements to be integrated again.
    if(gyroChange.norm() > 0.01f && pKF->mpImuPreintegrated)
        pKF->mpImuPreintegrated->Reintegrate();

    return motion;
}

// The same convention as Map::ApplyScaledRotation: x_new = Tyw * (scale * x).
void TransformKeyFrame(KeyFrame* pKF, const Sophus::SE3f& Tyw, float scale)
{
    Sophus::SE3f Twc = pKF->GetPoseInverse();
    Twc.translation() *= scale;
    pKF->SetPose((Tyw * Twc).inverse());
    pKF->SetVelocity(scale * (Tyw.rotationMatrix() * pKF->GetVelocity()));
}

// Collects the keyframes added after the window, oldest first. Returns false if
// the newest keyframe is not connected to the window any more.
bool KeyFramesAfterWindow(const Window& window, KeyFrame* pNewestKF, vector<KeyFrame*>& vpNewerKFs)
{
    const set<KeyFrame*> sWindow(window.vpKFs.begin(), window.vpKFs.end());
    for(KeyFrame* pKF = pNewestKF; pKF; pKF = pKF->mPrevKF)
    {
        if(sWindow.count(pKF))
        {
            reverse(vpNewerKFs.begin(), vpNewerKFs.end());
            return true;
        }
        vpNewerKFs.push_back(pKF);
    }
    return false;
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

// A BA running in its own thread.
struct LocalMapping::WindowedBAJob
{
    Map* pMap = nullptr;
    int bigChangeIdx = 0;     // of pMap at the start; loop closures increase it
    bool bMapChanged = false; // set by DiscardWindowedBA

    double timestamp = 0.0; // newest keyframe of the window
    float initTime = 0.f;   // mTinit at the start
    double olderMapShare = 0.0;
    double solveMs = 0.0;

    // The solver overwrites the keyframes and points of the window. Local
    // Mapping may merge or reintegrate the IMU measurements of the map
    // meanwhile, so the window has its own.
    Window window;
    vector<WindowedBAKeyFrame> previousKeyFrames;
    vector<Eigen::Vector3d> previousPoints;
    vector<unique_ptr<IMU::Preintegrated>> preintegrations;

    // Declared last, so destroyed first: the destructor waits for the solver,
    // which uses the members above.
    future<WindowedBAResult> result;

    bool IsFinished() const
    {
        return result.wait_for(chrono::seconds(0)) == future_status::ready;
    }
};

void LocalMapping::WindowedInertialRefinement()
{
    if(mpTracker->WindowedBAMode() == Tracking::WINDOWED_BA_OFF)
        return;

    if(!mpWindowedBAJob)
        StartWindowedBA();
    else if(mpWindowedBAJob->IsFinished())
        FinishWindowedBA();
}

void LocalMapping::DiscardWindowedBA()
{
    if(mpWindowedBAJob)
        mpWindowedBAJob->bMapChanged = true;
}

void LocalMapping::WaitForWindowedBA()
{
    mpWindowedBAJob.reset();
}

void LocalMapping::StartWindowedBA()
{
    if(mTinit < mfNextWindowedBA)
        return;

    Map* pMap = mpCurrentKeyFrame->GetMap();
    if(!pMap->isImuInitialized() || !pMap->GetIniertialBA1())
        return;
    if(!IsTrackingMap(pMap) || mpTracker->mState != Tracking::OK)
        return;

    shared_ptr<WindowedBAJob> pJob = make_shared<WindowedBAJob>();
    Window& window = pJob->window;
    window.vpKFs = NewestKeyFrames(mpCurrentKeyFrame, mpTracker->WindowedBAKeyFrames());
    if(window.vpKFs.size() < kMinKeyFrames)
        return;

    mfNextWindowedBA = mTinit + mpTracker->WindowedBAInterval();

    const bool bWindowOnly = mpTracker->WindowedBAMode() == Tracking::WINDOWED_BA_APPLY_WINDOW;
    pJob->olderMapShare = OlderMapShare(window);
    if(bWindowOnly && pJob->olderMapShare > kMaxOlderMapShare)
    {
        cout << "[IMU WINDOW BA] t=" << mpCurrentKeyFrame->mTimeStamp
             << " older_map_share=" << pJob->olderMapShare
             << " -> not started, window is tied to the older map" << endl;
        return;
    }

    AddWindowKeyFrames(window);
    AddWindowPoints(window);
    if(!mpTracker->WindowedBAExportDirectory().empty())
        ExportWindow(window, mpTracker->WindowedBAExportDirectory());

    for(WindowedBAKeyFrame& keyFrame : window.keyFrames)
    {
        if(!keyFrame.fromPrevious)
            continue;
        pJob->preintegrations.emplace_back(new IMU::Preintegrated(keyFrame.fromPrevious));
        keyFrame.fromPrevious = pJob->preintegrations.back().get();
    }
    pJob->previousKeyFrames = window.keyFrames;
    pJob->previousPoints = window.points;

    pJob->pMap = pMap;
    pJob->bigChangeIdx = pMap->GetLastBigChangeIdx();
    pJob->timestamp = mpCurrentKeyFrame->mTimeStamp;
    pJob->initTime = mTinit;

    // A window with its own gravity direction could not be joined to the rest
    // of the map, so the window-only correction always holds gravity.
    WindowedBAOptions options;
    options.fixGravity = mpTracker->WindowedBAFixGravity() || bWindowOnly;

    WindowedBAJob* pRunningJob = pJob.get(); // outlives the thread, see WindowedBAJob::result
    pJob->result = async(launch::async, [pRunningJob, options]()
    {
        const chrono::steady_clock::time_point t0 = chrono::steady_clock::now();
        Window& window = pRunningJob->window;
        const WindowedBAResult result =
            SolveWindowedInertialBA(window.keyFrames, window.points, window.observations, options);
        const chrono::steady_clock::time_point t1 = chrono::steady_clock::now();
        pRunningJob->solveMs = chrono::duration<double, milli>(t1 - t0).count();
        return result;
    });
    mpWindowedBAJob = pJob;
}

void LocalMapping::FinishWindowedBA()
{
    const shared_ptr<WindowedBAJob> pJob = move(mpWindowedBAJob);
    mpWindowedBAJob.reset();

    const WindowedBAResult result = pJob->result.get();
    const Window& window = pJob->window;
    Map* pMap = pJob->pMap;

    // Tracking holds this mutex while it processes a frame, so it can neither
    // use the map nor insert keyframes until the correction is complete.
    unique_lock<mutex> lock(pMap->mMutexMapUpdate);
    const chrono::steady_clock::time_point t0 = chrono::steady_clock::now();

    vector<KeyFrame*> vpNewerKFs;
    const bool bInterrupted = RefinementInterrupted(pMap);
    const bool bSameMap = !pJob->bMapChanged && mpCurrentKeyFrame->GetMap() == pMap &&
                          pMap->GetLastBigChangeIdx() == pJob->bigChangeIdx &&
                          KeyFramesAfterWindow(window, mpCurrentKeyFrame, vpNewerKFs);
    const bool bValid = result.valid && result.finalCost <= result.initialCost &&
                        result.scale > kMinScale && result.scale < kMaxScale;

    const int mode = mpTracker->WindowedBAMode();
    const bool bWindowOnly = mode == Tracking::WINDOWED_BA_APPLY_WINDOW;
    const bool bApply = mode != Tracking::WINDOWED_BA_LOG && bValid && bSameMap && !bInterrupted;

    string outcome = "log only";
    if(!bSameMap)
        outcome = "discarded, the map changed meanwhile";
    else if(bInterrupted)
        outcome = "interrupted";
    else if(!bValid)
        outcome = "invalid";
    else if(bApply)
        outcome = bWindowOnly ? "apply to window" : "apply";

    if(bApply)
        ApplyWindowedBA(*pJob, result, vpNewerKFs);
    const chrono::steady_clock::time_point t1 = chrono::steady_clock::now();

    cout << "[IMU WINDOW BA] t=" << pJob->timestamp
         << " mTinit=" << pJob->initTime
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
         << " ms=" << pJob->solveMs
         << " older_map_share=" << pJob->olderMapShare
         << " finished_t=" << mpCurrentKeyFrame->mTimeStamp
         << " newer_KFs=" << vpNewerKFs.size()
         << " apply_ms=" << chrono::duration<double, milli>(t1 - t0).count()
         << " -> " << outcome << endl;

    // An interrupted refinement is tried again at the next keyframe.
    if(bSameMap && bInterrupted)
        mfNextWindowedBA = mTinit;
}

void LocalMapping::ApplyWindowedBA(const WindowedBAJob& job, const WindowedBAResult& result,
                                   const vector<KeyFrame*>& vpNewerKFs)
{
    const Window& window = job.window;
    const bool bWindowOnly = mpTracker->WindowedBAMode() == Tracking::WINDOWED_BA_APPLY_WINDOW;

    // Keyframes waiting for Local Mapping follow the window as well. They stay
    // in the queue and are processed as usual afterwards.
    vector<KeyFrame*> vpQueuedKFs;
    {
        unique_lock<mutex> lock(mMutexNewKFs);
        for(KeyFrame* pKF : mlNewKeyFrames)
        {
            if(pKF->GetMap() == job.pMap)
                vpQueuedKFs.push_back(pKF);
        }
    }

    // 1. The change of shape, still at the scale of the map. The first keyframe
    //    of the window is fixed in the BA, so the older part of the map stays
    //    attached to it.
    map<KeyFrame*, Sophus::SE3f> motions;
    for(size_t i = 0; i < window.vpKFs.size(); ++i)
    {
        KeyFrame* pKF = window.vpKFs[i];
        if(!pKF->isBad()) // culled meanwhile
            motions[pKF] = CorrectKeyFrame(pKF, job.previousKeyFrames[i], window.keyFrames[i]);
    }

    vector<KeyFrame*> vpFollowingKFs = vpNewerKFs;
    vpFollowingKFs.insert(vpFollowingKFs.end(), vpQueuedKFs.begin(), vpQueuedKFs.end());
    for(KeyFrame* pKF : vpFollowingKFs)
        motions[pKF] = CorrectKeyFrame(pKF, job.previousKeyFrames.back(), window.keyFrames.back());

    set<MapPoint*> sPoints;
    for(size_t i = 0; i < window.vpMPs.size(); ++i)
    {
        MapPoint* pMP = window.vpMPs[i];
        if(pMP->isBad())
            continue;
        const Eigen::Vector3d change = window.points[i] - job.previousPoints[i];
        pMP->SetWorldPos(pMP->GetWorldPos() + change.cast<float>());
        sPoints.insert(pMP);
    }

    // Points that were not optimized move with their reference keyframe.
    for(const auto& entry : motions)
    {
        for(MapPoint* pMP : entry.first->GetMapPointMatches())
        {
            if(!pMP || pMP->isBad() || sPoints.count(pMP))
                continue;
            const auto reference = motions.find(pMP->GetReferenceKeyFrame());
            if(reference == motions.end())
                continue;
            pMP->SetWorldPos(reference->second * pMP->GetWorldPos());
            sPoints.insert(pMP);
        }
    }

    // 2. From the visual to the metric scale.
    const float scale = result.scale;
    KeyFrame* pNewestKF = vpQueuedKFs.empty() ? mpCurrentKeyFrame : vpQueuedKFs.back();
    if(bWindowOnly)
    {
        // The window and all that follows it, about its first camera center.
        const Eigen::Vector3f center = CameraFromWorld(window.keyFrames.front()).inverse().translation();
        const Sophus::SE3f Tyw(Eigen::Matrix3f::Identity(), (1.f - scale) * center);

        set<KeyFrame*> sCorrectedKFs;
        for(const auto& entry : motions)
        {
            TransformKeyFrame(entry.first, Tyw, scale);
            sCorrectedKFs.insert(entry.first);
        }
        for(MapPoint* pMP : sPoints)
        {
            pMP->SetWorldPos(Tyw * Eigen::Vector3f(scale * pMP->GetWorldPos()));
            pMP->UpdateNormalAndDepth();
        }
        mpTracker->UpdateFrameIMU(scale, pNewestKF->GetImuBias(), pNewestKF, &sCorrectedKFs);
    }
    else
    {
        // The whole map, which also turns to the estimated gravity.
        const Sophus::SE3f Tgw(result.Rwg.cast<float>().transpose(), Eigen::Vector3f::Zero());
        job.pMap->ApplyScaledRotation(Tgw, scale, true);
        for(KeyFrame* pKF : vpQueuedKFs)
            TransformKeyFrame(pKF, Tgw, scale);
        mpTracker->UpdateFrameIMU(scale, pNewestKF->GetImuBias(), pNewestKF);
    }

    job.pMap->IncreaseChangeIndex();
}

} // namespace ORB_SLAM3
