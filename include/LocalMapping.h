/**
* This file is part of ORB-SLAM3
*
* Copyright (C) 2017-2021 Carlos Campos, Richard Elvira, Juan J. Gómez Rodríguez, José M.M. Montiel and Juan D. Tardós, University of Zaragoza.
* Copyright (C) 2014-2016 Raúl Mur-Artal, José M.M. Montiel and Juan D. Tardós, University of Zaragoza.
*
* ORB-SLAM3 is free software: you can redistribute it and/or modify it under the terms of the GNU General Public
* License as published by the Free Software Foundation, either version 3 of the License, or
* (at your option) any later version.
*
* ORB-SLAM3 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even
* the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
* GNU General Public License for more details.
*
* You should have received a copy of the GNU General Public License along with ORB-SLAM3.
* If not, see <http://www.gnu.org/licenses/>.
*/


#ifndef LOCALMAPPING_H
#define LOCALMAPPING_H

#include "KeyFrame.h"
#include "Atlas.h"
#include "LoopClosing.h"
#include "Tracking.h"
#include "KeyFrameDatabase.h"
#include "Settings.h"

#include <memory>
#include <mutex>
#include <vector>


namespace ORB_SLAM3
{

class System;
class Tracking;
class LoopClosing;
class Atlas;
struct WindowedBAResult;

class LocalMapping
{
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    LocalMapping(System* pSys, Atlas* pAtlas, const float bMonocular, bool bInertial, const string &_strSeqName=std::string());

    void SetLoopCloser(LoopClosing* pLoopCloser);

    void SetTracker(Tracking* pTracker);

    // Main function
    void Run();

    void InsertKeyFrame(KeyFrame* pKF);
    void EmptyQueue();

    // Thread Synch
    void RequestStop();
    void RequestReset();
    void RequestResetActiveMap(Map* pMap);

    // Project option (IMU.KeepMapOnEarlyLoss): undoes the IMU initialization
    // of pMap in the Local Mapping thread and waits until that is done.
    // Called by Tracking without the map update mutex held. Defined in
    // project/inertial/EarlyLossRecovery.cc.
    void RequestImuRollback(Map* pMap);
    bool Stop();
    void Release();
    bool isStopped();
    bool stopRequested();
    bool AcceptKeyFrames();
    void SetAcceptKeyFrames(bool flag);
    bool SetNotStop(bool flag);

    void InterruptBA();

    void RequestFinish();
    bool isFinished();

    int KeyframesInQueue(){
        unique_lock<std::mutex> lock(mMutexNewKFs);
        return mlNewKeyFrames.size();
    }

    bool IsInitializing();
    double GetCurrKFTime();
    KeyFrame* GetCurrKF();

    std::mutex mMutexImuInit;

    Eigen::MatrixXd mcovInertial;
    Eigen::Matrix3d mRwg;
    Eigen::Vector3d mbg;
    Eigen::Vector3d mba;
    double mScale;
    double mInitTime;
    double mCostTime;

    unsigned int mInitSect;
    unsigned int mIdxInit;
    unsigned int mnKFs;
    double mFirstTs;
    int mnMatchesInliers;

    // For debugging (erase in normal mode)
    int mInitFr;
    int mIdxIteration;
    string strSequence;

    bool mbNotBA1;
    bool mbNotBA2;
    bool mbBadImu;

    bool mbWriteStats;

    // not consider far points (clouds)
    bool mbFarPoints;
    float mThFarPoints;

#ifdef REGISTER_TIMES
    vector<double> vdKFInsert_ms;
    vector<double> vdMPCulling_ms;
    vector<double> vdMPCreation_ms;
    vector<double> vdLBA_ms;
    vector<double> vdKFCulling_ms;
    vector<double> vdLMTotal_ms;


    vector<double> vdLBASync_ms;
    vector<double> vdKFCullingSync_ms;
    vector<int> vnLBA_edges;
    vector<int> vnLBA_KFopt;
    vector<int> vnLBA_KFfixed;
    vector<int> vnLBA_MPs;
    int nLBA_exec;
    int nLBA_abort;
#endif
protected:

    bool CheckNewKeyFrames();
    void ProcessNewKeyFrame();

    // Project fix: true if the oldest queued keyframe belongs to pMap.
    // Tracking may start a new map while InitializeIMU runs; keyframes of
    // the new map are then queued behind those of pMap and must not be
    // processed as part of pMap's initialization.
    bool CheckNewKeyFramesOfMap(Map* pMap);

    // Project fix: true if pMap is the atlas's current map, which is the map
    // tracking works on.
    bool IsTrackingMap(Map* pMap);

    // Project option (IMU.VIBA2MinTurning): true while the second inertial BA
    // is due next but the map has not turned enough for it.
    bool WaitsForTurningBeforeBA2();
    void CreateNewMapPoints();

    void MapPointCulling();
    void SearchInNeighbors();
    void KeyFrameCulling();

    System *mpSystem;

    bool mbMonocular;
    bool mbInertial;

    void ResetIfRequested();
    bool mbResetRequested;
    bool mbResetRequestedActiveMap;
    Map* mpMapToReset;
    std::mutex mMutexReset;

    bool CheckFinish();
    void SetFinish();
    bool mbFinishRequested;
    bool mbFinished;
    std::mutex mMutexFinish;

    Atlas* mpAtlas;

    LoopClosing* mpLoopCloser;
    Tracking* mpTracker;

    std::list<KeyFrame*> mlNewKeyFrames;

    KeyFrame* mpCurrentKeyFrame;

    std::list<MapPoint*> mlpRecentAddedMapPoints;

    std::mutex mMutexNewKFs;

    bool mbAbortBA;

    bool mbStopped;
    bool mbStopRequested;
    bool mbNotStop;
    std::mutex mMutexStop;

    bool mbAcceptKeyFrames;
    std::mutex mMutexAccept;

    void InitializeIMU(float priorG = 1e2, float priorA = 1e6, bool bFirst = false);

    // Project option (IMU.PreInitThinInterval): removes keyframes from the
    // temporally ordered chain vpKF so that kept keyframes are at least
    // interval seconds apart. Returns false, removing nothing, if fewer than
    // nMinKF keyframes or less than minTime seconds would remain.
    bool ThinKeyFramesForImuInit(std::vector<KeyFrame*>& vpKF, float interval, int nMinKF, float minTime);

    // Project option (IMU.PreInitMinExcitation): IMU excitation over the
    // temporally ordered keyframes vpKF, in m/s^2. Each keyframe's
    // preintegration gives the mean specific force since the previous
    // keyframe (delta velocity / delta time, in the previous keyframe's body
    // frame); the result is the standard deviation of these vectors, as in
    // the VINS-Mono initialization check. It is near zero for constant
    // velocity without rotation, where IMU initialization is degenerate.
    float ImuExcitation(const std::vector<KeyFrame*>& vpKF);

    // Project option (IMU.PreInitWindow): the keyframes of vpKF (temporally
    // ordered) no older than `length` seconds before the newest one.
    std::vector<KeyFrame*> RecentKeyFrames(const std::vector<KeyFrame*>& vpKF, float length);

    // Project option (IMU.InitCheckMode): RMS of the true acceleration over
    // the keyframes vpKF, in m/s^2, from each keyframe's preintegrated
    // velocity change rotated into the world frame plus the estimated
    // gravity Rwg * (0, 0, -g). It does not depend on the scale.
    float GravityFreeAccelerationRms(const std::vector<KeyFrame*>& vpKF, const Eigen::Matrix3d& Rwg);
    void ScaleRefinement();

    // Project option (IMU.LifetimeRefinement): inertial-only refinement of
    // the whole map with fixed poses, repeated for as long as the map lives.
    // Upstream stops ScaleRefinement at mTinit = 50 s or 200 keyframes.
    // Starts one interval after the second inertial BA (VIBA 2).
    void LifetimeRefinement();

    // mTinit at which the next lifetime refinement is due.
    float mfNextLifetimeRefinement = 0.f;

    // Project option (IMU.WindowedBA): visual-inertial BA over the newest
    // keyframes with free poses and explicit scale, repeated for as long as
    // the map lives. Starts one interval after the first inertial BA
    // (VIBA 1). Defined in project/inertial/WindowedInertialRefinement.cc.
    //
    // Called at every keyframe: starts the solver in its own thread when it is
    // due, and applies the result at the first keyframe after it is done.
    void WindowedInertialRefinement();

    struct WindowedBAJob;
    std::shared_ptr<WindowedBAJob> mpWindowedBAJob; // null = none running

    void StartWindowedBA();
    void FinishWindowedBA();

    // vpNewerKFs: the keyframes added since the start. Call with the update
    // mutex of the job's map held. Returns the number of keyframes at the start
    // of the window that keep their poses (IMU.WindowedBAUpdateKeyFrames).
    size_t ApplyWindowedBA(const WindowedBAJob& job, const WindowedBAResult& result,
                           const std::vector<KeyFrame*>& vpNewerKFs);

    // To be called before Local Mapping changes the whole map: the result of a
    // running BA then no longer fits and is not applied.
    void DiscardWindowedBA();

    // Waits for a running BA and drops its result.
    void WaitForWindowedBA();

    // mTinit at which the next windowed BA is due.
    float mfNextWindowedBA = 0.f;

    // Timestamp of the newest keyframe that has taken the result of a windowed
    // BA. The keyframes of a new map are always newer.
    double mdLastWindowedBAKeyFrame = -1.0;

    // Project option (IMU.WindowedBAScaleDrift): how well the size of the
    // newest part of the map is known. Each windowed BA leaves its relative
    // standard deviation here, and the next one takes it as a prior, widened
    // by the drift expected since. Any other change of the map clears it.
    struct MapScaleKnowledge
    {
        Map* pMap = nullptr; // null = nothing known
        int bigChangeIdx = 0;
        double timestamp = 0.0;
        double relativeSigma = 0.0;
    };
    MapScaleKnowledge mMapScaleKnowledge;

    // Relative standard deviation of the map's size at the given time, or 0 if
    // it is not known or the option is off.
    double MapScaleSigma(Map* pMap, double timestamp) const;

    // Project option (IMU.InitScaleGate): the windowed visual-inertial BA on
    // the window of the first IMU initialization, starting from the
    // inertial-only estimate in mScale, mRwg. Returns true if its scale is
    // observed well enough; mScale, mRwg, mbg, mba, the biases of vpKF and
    // the velocities of vpWindow then hold its estimate. Otherwise nothing
    // is changed. priorA is the information of the zero-mean accelerometer
    // bias prior, as in InitializeIMU (0 = none). Defined in
    // project/inertial/ImuInitScaleGate.cc.
    //
    // multiStart: also start from scales 1, 4 and 16 (the first
    // initialization only; afterwards the map is metric). maxSigma: the
    // largest relative scale sigma accepted. An accepted sigma is stored in
    // mdAcceptedScaleSigma.
    bool ScaleGateAccepts(const std::vector<KeyFrame*>& vpWindow, const std::vector<KeyFrame*>& vpKF,
                          float priorA, bool multiStart, double maxSigma);

    // Relative scale sigma of the last accepted gate estimate.
    double mdAcceptedScaleSigma = 0.0;

    // Map and keyframe time at which the next gated attempt is due.
    Map* mpScaleGateMap = nullptr;
    double mdNextScaleGate = 0.0;

    // Executes a rollback requested by RequestImuRollback, between keyframes.
    void RollBackImuIfRequested();
    bool mbImuRollbackRequested = false;
    Map* mpMapToRollBack = nullptr;

    // True if a refinement of pMap must not be applied: a reset is pending,
    // tracking has moved to another map, or a stop was requested. Loop
    // closing requests a stop after computing its correction in the current
    // map frame, so the map must not change before that is applied.
    // Call with pMap's update mutex held.
    bool RefinementInterrupted(Map* pMap);

    bool bInitializing;

    Eigen::MatrixXd infoInertial;
    int mNumLM;
    int mNumKFCulling;

    float mTinit;

    int countRefinement;

    //DEBUG
    ofstream f_lm;

    };

} //namespace ORB_SLAM

#endif // LOCALMAPPING_H
