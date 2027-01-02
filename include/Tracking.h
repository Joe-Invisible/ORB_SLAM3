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


#ifndef TRACKING_H
#define TRACKING_H

#include <opencv2/core/core.hpp>
#include <opencv2/features2d/features2d.hpp>

#include "Atlas.h"
#include "Frame.h"
#include "ORBVocabulary.h"
#include "KeyFrameDatabase.h"
#include "ORBextractor.h"
#include "ImuTypes.h"
#include "Settings.h"

#include "GeometricCamera.h"

#include "project/object/ObjectFrameObservation.h"

#include <atomic>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <unordered_set>

namespace project_filtering { class AsyncSemantics; class DepthMotionCheck; struct SemanticFrameResult; }

namespace ORB_SLAM3
{

class Viewer;
class FrameDrawer;
class MapDrawer;
class Atlas;
class LocalMapping;
class LoopClosing;
class System;
class Settings;

class Tracking
{  

public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    Tracking(System* pSys, ORBVocabulary* pVoc, FrameDrawer* pFrameDrawer, MapDrawer* pMapDrawer, Atlas* pAtlas,
             KeyFrameDatabase* pKFDB, const string &strSettingPath, const int sensor, Settings* settings, const string &_nameSeq=std::string());

    ~Tracking();

    // Parse the config file
    bool ParseCamParamFile(cv::FileStorage &fSettings);
    bool ParseORBParamFile(cv::FileStorage &fSettings);
    bool ParseIMUParamFile(cv::FileStorage &fSettings);

    // Preprocess the input and call Track(). Extract features and performs stereo matching.
    Sophus::SE3f GrabImageStereo(const cv::Mat &imRectLeft,const cv::Mat &imRectRight, const double &timestamp, string filename);
    Sophus::SE3f GrabImageRGBD(const cv::Mat& imRGB, const cv::Mat& imD,
                              const double& timestamp, string filename,
                              const cv::Mat& exclusionMask = cv::Mat(),
                              bool rejectMasked = true,
                              project_filtering::FeatureFilterStats* stats = nullptr,
                              const cv::Mat* semanticImage = nullptr);
    Sophus::SE3f GrabImageMonocular(const cv::Mat &im, const double &timestamp, string filename, const cv::Mat& exclusionMask = cv::Mat(), bool rejectMasked = true, project_filtering::FeatureFilterStats* stats = nullptr,
                                   const cv::Mat* semanticImage = nullptr);

    void SetAsyncSemantics(project_filtering::AsyncSemantics* worker);
    bool AsyncSemanticsEnabled() const { return mbAsyncSemanticsEnabled.load(); }
    cv::Mat LatestSegmentedFrame() const;
    // Preview published by the object observation sink; empty without one.
    cv::Mat LatestObjectFrame() const;

    // Receives per-frame object observations when async semantics is enabled.
    // Set before the first frame.
    void SetObjectObservationSink(std::shared_ptr<project_object::ObjectObservationSink> sink);

    void GrabImuData(const IMU::Point &imuMeasurement);

    void SetLocalMapper(LocalMapping* pLocalMapper);
    void SetLoopClosing(LoopClosing* pLoopClosing);
    void SetViewer(Viewer* pViewer);
    void SetStepByStep(bool bSet);
    bool GetStepByStep();

    // Load new settings
    // The focal lenght should be similar or scale prediction will fail when projecting points
    void ChangeCalibration(const string &strSettingPath);

    // Use this function if you have deactivated local mapping and you only want to localize the camera.
    void InformOnlyTracking(const bool &flag);

    // pScaledKFs: the only keyframes that were rescaled by s; by default the
    // whole map was.
    void UpdateFrameIMU(const float s, const IMU::Bias &b, KeyFrame* pCurrentKeyFrame,
                        const std::set<KeyFrame*>* pScaledKFs = nullptr);
    KeyFrame* GetLastKeyFrame()
    {
        return mpLastKeyFrame;
    }

    void CreateMapInAtlas();
    //std::mutex mMutexTracks;

    //--
    void NewDataset();
    int GetNumberDataset();
    int GetMatchesInliers();

    //DEBUG
    void SaveSubTrajectory(string strNameFile_frames, string strNameFile_kf, string strFolder="");
    void SaveSubTrajectory(string strNameFile_frames, string strNameFile_kf, Map* pMap);

    float GetImageScale();

#ifdef REGISTER_LOOP
    void RequestStop();
    bool isStopped();
    void Release();
    bool stopRequested();
#endif

public:

    // Project option read by LocalMapping (see mfPreInitThinInterval).
    float PreInitThinInterval() const { return mfPreInitThinInterval; }
    float PreInitMinExcitation() const { return mfPreInitMinExcitation; }
    float PreInitWindow() const { return mfPreInitWindow; }
    int InitCheckMode() const { return mnInitCheckMode; }
    float InitMinRelativeScaleRise() const { return mfInitMinRelativeScaleRise; }
    float InitMinAcceleration() const { return mfInitMinAcceleration; }

    // Project option read by LocalMapping::LifetimeRefinement. Poses stay
    // fixed in both active modes.
    enum eLifetimeRefinement{
        LIFETIME_REFINEMENT_OFF=0,      // upstream schedule (ScaleRefinement)
        LIFETIME_REFINEMENT_SCALE=1,    // scale and gravity direction
        LIFETIME_REFINEMENT_JOINT=2     // also velocities and one pair of biases
    };
    int LifetimeRefinementMode() const { return mnLifetimeRefinement; }
    float LifetimeRefinementInterval() const { return mfLifetimeRefinementInterval; }

    // Project option read by LocalMapping::WindowedInertialRefinement.
    enum eWindowedBA{
        WINDOWED_BA_OFF=0,
        WINDOWED_BA_LOG=1,          // compute and log, leave the map unchanged
        WINDOWED_BA_APPLY=2,        // apply, rescale the whole map
        WINDOWED_BA_APPLY_WINDOW=3  // apply, rescale only the window
    };
    int WindowedBAMode() const { return mnWindowedBA; }
    int WindowedBAKeyFrames() const { return mnWindowedBAKeyFrames; }
    float WindowedBAInterval() const { return mfWindowedBAInterval; }
    bool WindowedBAFixGravity() const { return mbWindowedBAFixGravity; }
    int WindowedBAUpdateKeyFrames() const { return mnWindowedBAUpdateKeyFrames; }
    float WindowedBAAccBiasSigma() const { return mfWindowedBAAccBiasSigma; }
    float WindowedBAScaleDrift() const { return mfWindowedBAScaleDrift; }
    float WindowedBAMaxScaleSigma() const { return mfWindowedBAMaxScaleSigma; }
    bool WindowedBARedoShortWindows() const { return mbWindowedBARedoShortWindows; }

    // Project option (IMU.KeepMapOnEarlyLoss): when tracking fails before the
    // second inertial BA, keep a map of at least kMinKeyFramesToKeep
    // keyframes instead of resetting it, undo its IMU initialization, and
    // relocalize visually. Upstream resets the map.
    bool KeepMapOnEarlyLoss() const { return mbKeepMapOnEarlyLoss; }
    static const int kMinKeyFramesToKeep = 10;

    // Project option (IMU.InitScaleGate), see LocalMapping::ScaleGateAccepts.
    // A maximum sigma of 0 never accepts: tracking stays visual and every
    // attempt is only logged.
    bool InitScaleGate() const { return mbInitScaleGate; }
    float InitMaxScaleSigma() const { return mfInitMaxScaleSigma; }
    float InitGateWindow() const { return mfInitGateWindow; }
    float InitGateInterval() const { return mfInitGateInterval; }
    float InitMaxImuChi2() const { return mfInitMaxImuChi2; }
    float InitGateMinSpan() const { return mfInitGateMinSpan; }
    bool InitGateMultiStart() const { return mbInitGateMultiStart; }
    bool InitGateRefine() const { return mbInitGateRefine; }

    // Project option (IMU.VIBA2MinTurning, degrees), see
    // LocalMapping::WaitsForTurningBeforeBA2. 0 = upstream.
    float Viba2MinTurning() const { return mfViba2MinTurning; }

    // Project option (IMU.VIBA2AccBiasSigma, m/s^2): information of the
    // zero-mean accelerometer bias prior in VIBA 2. 0 = no prior (upstream).
    float Viba2AccBiasInformation() const
    {
        const float sigma = mfViba2AccBiasSigma;
        return sigma > 0.f ? 1.f / (sigma * sigma) : 0.f;
    }
    const std::string& WindowedBAExportDirectory() const { return msWindowedBAExportDirectory; }

    // Tracking states
    enum eTrackingState{
        SYSTEM_NOT_READY=-1,
        NO_IMAGES_YET=0,
        NOT_INITIALIZED=1,
        OK=2,
        RECENTLY_LOST=3,
        LOST=4,
        OK_KLT=5
    };

    eTrackingState mState;
    eTrackingState mLastProcessedState;

    // Input sensor
    int mSensor;

    // Current Frame
    Frame mCurrentFrame;
    Frame mLastFrame;

    cv::Mat mImGray;

    // Initialization Variables (Monocular)
    std::vector<int> mvIniLastMatches;
    std::vector<int> mvIniMatches;
    std::vector<cv::Point2f> mvbPrevMatched;
    std::vector<cv::Point3f> mvIniP3D;
    Frame mInitialFrame;

    // Lists used to recover the full camera trajectory at the end of the execution.
    // Basically we store the reference keyframe for each frame and its relative transformation
    list<Sophus::SE3f> mlRelativeFramePoses;
    list<KeyFrame*> mlpReferences;
    list<double> mlFrameTimes;
    list<bool> mlbLost;

    // frames with estimated pose
    int mTrackedFr;
    bool mbStep;

    // True if local mapping is deactivated and we are performing only localization
    bool mbOnlyTracking;

    void Reset(bool bLocMap = false);
    void ResetActiveMap(bool bLocMap = false);

    float mMeanTrack;
    bool mbInitWith3KFs;
    double t0; // time-stamp of first read frame
    double t0vis; // time-stamp of first inserted keyframe
    double t0IMU; // time-stamp of IMU initialization
    bool mFastInit = false;


    vector<MapPoint*> GetLocalMapMPS();

    bool mbWriteStats;

#ifdef REGISTER_TIMES
    void LocalMapStats2File();
    void TrackStats2File();
    void PrintTimeStats();

    vector<double> vdRectStereo_ms;
    vector<double> vdResizeImage_ms;
    vector<double> vdORBExtract_ms;
    vector<double> vdStereoMatch_ms;
    vector<double> vdIMUInteg_ms;
    vector<double> vdPosePred_ms;
    vector<double> vdLMTrack_ms;
    vector<double> vdNewKF_ms;
    vector<double> vdTrackTotal_ms;
#endif

protected:

    // Main tracking function. It is independent of the input sensor.
    void Track();

    // Asynchronous per-frame semantics (project modification).
    //
    // Every frame is submitted before Track() and its tracking state is
    // snapshotted after Track(). Results are drained at the start of a later
    // Track() call, applied to the keyframe built from that frame (if any),
    // and joined with the snapshot into an object observation.
    void SubmitSemanticFrame(const cv::Mat& image);
    // depth: the RGB-D depth image of the current frame, CV_32F in metres;
    // empty for other sensors.
    void RecordSemanticFrame(const cv::Mat& depth = cv::Mat());
    void RegisterSemanticKeyFrame(KeyFrame* keyframe);
    void ApplySemanticResults(Map* map);
    void ApplySemanticToKeyFrame(KeyFrame* keyframe, project_filtering::SemanticFrameResult& result,
                                 Map* map);
    void DeliverObjectObservation(project_filtering::SemanticFrameResult& result, long keyframe);
    void PruneSemanticFrames();
    void InvalidateSemanticWork();

    project_filtering::AsyncSemantics* mpAsyncSemantics = nullptr;
    std::atomic<bool> mbAsyncSemanticsEnabled{false};
    std::shared_ptr<project_object::ObjectObservationSink> mpObjectObservationSink;
    bool mbHaveSemanticEvidence = false;

    // Set while the current frame has a job in the worker, so frames whose
    // job was discarded by a reset during Track() are not snapshotted.
    bool mbCurrentFrameSubmitted = false;

    // Tracking snapshots of submitted frames, awaiting their results.
    std::deque<project_object::ObjectFrameObservation,
               Eigen::aligned_allocator<project_object::ObjectFrameObservation>> mSemanticFrames;

    // Keyframes awaiting the result of the frame they were built from,
    // keyed by KeyFrame::mnFrameId.
    std::map<unsigned long, KeyFrame*> mSemanticKeyFrames;

    // Monocular initialization: the reference frame becomes a keyframe only
    // when initialization succeeds, possibly after its result has arrived.
    std::unique_ptr<project_filtering::SemanticFrameResult> mpInitialSemanticResult;
    int mnDynamicLocalCandidates = 0;

    // Map initialization for stereo and RGB-D
    void StereoInitialization();

    // Map initialization for monocular
    void MonocularInitialization();
    //void CreateNewMapPoints();
    void CreateInitialMapMonocular();

    void CheckReplacedInLastFrame();
    bool TrackReferenceKeyFrame();
    void UpdateLastFrame();
    bool TrackWithMotionModel();
    bool PredictStateIMU();

    bool Relocalization();

    void UpdateLocalMap();
    void UpdateLocalPoints();
    void UpdateLocalKeyFrames();

    bool TrackLocalMap();
    void SearchLocalPoints();

    bool NeedNewKeyFrame();
    void CreateNewKeyFrame();

    // Perform preintegration from last frame
    void PreintegrateIMU();

    // During a gap in the IMU stream, holds the turning rate between the last
    // two tracked frames instead of that of the last IMU sample.
    void HoldTrackedRotation();

    // Reset IMU biases and compute frame velocity
    void ResetFrameIMU();

    bool mbMapUpdated;

    // Imu preintegration from last frame
    IMU::Preintegrated *mpImuPreintegratedFromLastKF;

    // Queue of IMU measurements between frames
    std::list<IMU::Point> mlQueueImuData;

    // Vector of IMU measurements from previous to current frame (to be filled by PreintegrateIMU)
    std::vector<IMU::Point> mvImuFromLastFrame;

    // Newest IMU sample used so far, held while no new ones arrive (null = none yet).
    // During a gap, HoldTrackedRotation replaces its turning rate.
    std::unique_ptr<IMU::Point> mpLastImuPoint;

    std::mutex mMutexImuQueue;

    // Imu calibration parameters
    IMU::Calib *mpImuCalib;

    // Last Bias Estimation (at keyframe creation)
    IMU::Bias mLastBias;

    // In case of performing only localization, this flag is true when there are no matches to
    // points in the map. Still tracking will continue if there are enough matches with temporal points.
    // In that case we are doing visual odometry. The system will try to do relocalization to recover
    // "zero-drift" localization to the map.
    bool mbVO;

    //Other Thread Pointers
    LocalMapping* mpLocalMapper;
    LoopClosing* mpLoopClosing;

    //ORB
    ORBextractor* mpORBextractorLeft, *mpORBextractorRight;
    ORBextractor* mpIniORBextractor;

    //BoW
    ORBVocabulary* mpORBVocabulary;
    KeyFrameDatabase* mpKeyFrameDB;

    // Initalization (only for monocular)
    bool mbReadyToInitializate;
    bool mbSetInit;

    //Local Map
    KeyFrame* mpReferenceKF;
    std::vector<KeyFrame*> mvpLocalKeyFrames;
    std::vector<MapPoint*> mvpLocalMapPoints;
    
    // System
    System* mpSystem;
    
    //Drawers
    Viewer* mpViewer;
    FrameDrawer* mpFrameDrawer;
    MapDrawer* mpMapDrawer;
    bool bStepByStep;

    //Atlas
    Atlas* mpAtlas;

    //Calibration matrix
    cv::Mat mK;
    Eigen::Matrix3f mK_;
    cv::Mat mDistCoef;
    float mbf;
    float mImageScale;

    float mImuFreq;
    double mImuPer;
    bool mInsertKFsLost;

    // Project option, off by default (upstream behaviour): before IMU
    // initialization, also insert keyframes on the visual criteria, at
    // least mfPreInitMinKeyFrameInterval seconds apart.
    bool mbPreInitVisualKeyFrames = false;
    float mfPreInitMinKeyFrameInterval = 0.1f;

    // Project option, 0 (off) by default: shortest time in seconds between the
    // two views of the first monocular map (Initializer.MinViewGap). Views
    // that are too close together give poor depths, and the points soon stop
    // fitting. The IMU modes start over after one second, so it must stay
    // well below that.
    float mfInitMinViewGap = 0.f;

    // Project option, off by default (RGBD.MotionCheck): find moving objects
    // by comparing each depth image with earlier ones.
    //
    // MaskMovingObjects adds them to the exclusion mask before the features
    // are selected. LearnFromDepth stores the image once its pose is known.
    cv::Mat MaskMovingObjects(const cv::Mat& depth, double timestamp, const cv::Mat& exclusionMask);
    void LearnFromDepth();
    // Follows corrections of the map by means of the last reference keyframe.
    void MoveDepthViewsWithMap();
    std::shared_ptr<project_filtering::DepthMotionCheck> mpMotionCheck;
    bool mbMotionCheck = false;
    KeyFrame* mpMotionReference = nullptr;
    Sophus::SE3f mMotionReferencePose;

    // Project options for RGB-D after tracking is lost (RGBD.RestartSeconds,
    // RGBD.MinStartFeatures, RGBD.LinkNewMap), by default as upstream.
    //
    // EnoughUnmatchedImages returns true once the images had enough features
    // to start a map for some time, but could not be matched to the old one.
    bool EnoughUnmatchedImages();
    float mfRestartSeconds = 0.f;
    int mnMinStartFeatures = 500;
    bool mbLinkNewMap = false;
    double mUsableSince = -1.0;

    // Last pose while tracking worked. A linked new map starts here: the
    // camera moved on meanwhile, so the link is only a rough estimate.
    Sophus::SE3f mLastTrackedPose;

    // Project option, 0 (off) by default: LocalMapping thins the keyframe
    // chain to at least this spacing just before the first IMU
    // initialization (see LocalMapping::ThinKeyFramesForImuInit).
    float mfPreInitThinInterval = 0.f;

    // Project option, 0 (off) by default: LocalMapping postpones the first
    // IMU initialization until the IMU excitation over the keyframe window
    // reaches this value in m/s^2 (see LocalMapping::ImuExcitation).
    float mfPreInitMinExcitation = 0.f;

    // Project option, 0 (off, whole map) by default: the first IMU
    // initialization uses only the keyframes of the last this many seconds
    // (see LocalMapping::InitializeIMU).
    float mfPreInitWindow = 0.f;

    // Project option: acceptance check on the first IMU initialization
    // (see LocalMapping::InitializeIMU). Mode 0 = off, 1 = log the
    // measures only, 2 = reject an initialization whose scale is not
    // observable. Thresholds of 0 disable the corresponding test.
    int mnInitCheckMode = 0;
    float mfInitMinRelativeScaleRise = 0.f;
    float mfInitMinAcceleration = 0.f;

    // Project option: inertial refinement over the whole life of the map
    // (an eLifetimeRefinement value) and its period in seconds.
    int mnLifetimeRefinement = LIFETIME_REFINEMENT_OFF;
    float mfLifetimeRefinementInterval = 10.f;

    // Project option: windowed visual-inertial BA (an eWindowedBA value),
    // its window length in keyframes and its period in seconds.
    int mnWindowedBA = WINDOWED_BA_OFF;
    int mnWindowedBAKeyFrames = 100;
    float mfWindowedBAInterval = 5.f;
    // Hold gravity at the map's direction in every window (IMU.WindowedBAFixGravity).
    bool mbWindowedBAFixGravity = false;
    // Newest keyframes of a window that take its result in the window-only
    // mode, 0 = all of them (IMU.WindowedBAUpdateKeyFrames).
    int mnWindowedBAUpdateKeyFrames = 0;
    // Prior on the accelerometer bias in every window in m/s^2, 0 = none
    // (IMU.WindowedBAAccBiasSigma).
    float mfWindowedBAAccBiasSigma = 0.f;
    // Expected relative drift of the map's size from one window to the next,
    // 0 = no memory of earlier windows (IMU.WindowedBAScaleDrift).
    float mfWindowedBAScaleDrift = 0.f;
    // Largest relative standard deviation of the scale with which a window is
    // still applied, 0 = no limit (IMU.WindowedBAMaxScaleSigma).
    float mfWindowedBAMaxScaleSigma = 0.f;
    // Results of windows shorter than mnWindowedBAKeyFrames are provisional:
    // later windows correct the same keyframes again, up to and including the
    // first full window (IMU.WindowedBARedoShortWindows).
    bool mbWindowedBARedoShortWindows = false;
    std::string msWindowedBAExportDirectory; // empty = no export

    // Project option: see KeepMapOnEarlyLoss(). A rollback decided while the
    // map update mutex is held runs at the start of the next frame.
    bool mbKeepMapOnEarlyLoss = false;

    // Project option: see InitScaleGate().
    bool mbInitScaleGate = false;
    float mfInitMaxScaleSigma = 0.1f;
    float mfInitGateWindow = 10.f;
    float mfInitGateInterval = 1.f;
    float mfInitMaxImuChi2 = 0.f;
    float mfInitGateMinSpan = 0.f;
    bool mbInitGateMultiStart = false;
    bool mbInitGateRefine = false;

    // Project option: see Viba2MinTurning().
    float mfViba2MinTurning = 0.f;

    // Project option: see Viba2AccBiasInformation().
    float mfViba2AccBiasSigma = 0.f;

    // Project option (IMU.PreInitMinInliers): inliers TrackLocalMap needs in
    // monocular-inertial mode before IMU initialization. Upstream: 50.
    // Campos et al. (ICRA 2020) describe this phase as pure monocular SLAM,
    // whose threshold is 30.
    int mnPreInitMinInliers = 50;
    void PrintInitScaleGate() const;
    bool mbImuRollbackPending = false;
    void RollBackImuInitialization(Map* pMap);

    //New KeyFrame rules (according to fps)
    int mMinFrames;
    int mMaxFrames;

    int mnFirstImuFrameId;
    int mnFramesToResetIMU;

    // Threshold close/far points
    // Points seen as close by the stereo/RGBD sensor are considered reliable
    // and inserted from just one frame. Far points requiere a match in two keyframes.
    float mThDepth;

    // For RGB-D inputs only. For some datasets (e.g. TUM) the depthmap values are scaled.
    float mDepthMapFactor;

    //Current matches in frame
    int mnMatchesInliers;

    //Last Frame, KeyFrame and Relocalisation Info
    KeyFrame* mpLastKeyFrame;
    unsigned int mnLastKeyFrameId;
    unsigned int mnLastRelocFrameId;
    double mTimeStampLost;
    double time_recently_lost;

    unsigned int mnFirstFrameId;
    unsigned int mnInitialFrameId;
    unsigned int mnLastInitFrameId;

    bool mbCreatedMap;

    //Motion Model
    bool mbVelocity{false};
    Sophus::SE3f mVelocity;

    //Color order (true RGB, false BGR, ignored if grayscale)
    bool mbRGB;

    list<MapPoint*> mlpTemporalPoints;

    //int nMapChangeIndex;

    int mnNumDataset;

    ofstream f_track_stats;

    ofstream f_track_times;
    double mTime_PreIntIMU;
    double mTime_PosePred;
    double mTime_LocalMapTrack;
    double mTime_NewKF_Dec;

    GeometricCamera* mpCamera, *mpCamera2;

    int initID, lastID;

    Sophus::SE3f mTlr;

    void newParameterLoader(Settings* settings);

#ifdef REGISTER_LOOP
    bool Stop();

    bool mbStopped;
    bool mbStopRequested;
    bool mbNotStop;
    std::mutex mMutexStop;
#endif

public:
    cv::Mat mImRight;
};

} //namespace ORB_SLAM

#endif // TRACKING_H
