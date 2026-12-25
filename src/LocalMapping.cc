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


#include "LocalMapping.h"
#include "LoopClosing.h"
#include "ORBmatcher.h"
#include "Optimizer.h"
#include "Converter.h"
#include "GeometricTools.h"
#include "System.h"

#include<mutex>
#include<chrono>
#include<cmath>
#include<cstdlib>

namespace ORB_SLAM3
{

LocalMapping::LocalMapping(System* pSys, Atlas *pAtlas, const float bMonocular, bool bInertial, const string &_strSeqName):
    mpSystem(pSys), mbMonocular(bMonocular), mbInertial(bInertial), mbResetRequested(false), mbResetRequestedActiveMap(false), mbFinishRequested(false), mbFinished(true), mpAtlas(pAtlas), bInitializing(false),
    mbAbortBA(false), mbStopped(false), mbStopRequested(false), mbNotStop(false), mbAcceptKeyFrames(true),
    mIdxInit(0), mScale(1.0), mInitSect(0), mbNotBA1(true), mbNotBA2(true), mIdxIteration(0), infoInertial(Eigen::MatrixXd::Zero(9,9))
{
    mnMatchesInliers = 0;

    mbBadImu = false;

    mTinit = 0.f;

    mNumLM = 0;
    mNumKFCulling=0;

#ifdef REGISTER_TIMES
    nLBA_exec = 0;
    nLBA_abort = 0;
#endif

}

void LocalMapping::SetLoopCloser(LoopClosing* pLoopCloser)
{
    mpLoopCloser = pLoopCloser;
}

void LocalMapping::SetTracker(Tracking *pTracker)
{
    mpTracker=pTracker;
}

void LocalMapping::Run()
{
    // Detailed per-keyframe initialization tracing is explicitly opt-in.
    const char* initDebugEnv = std::getenv("ORB_SLAM3_IMU_INIT_DEBUG");
    const bool logImuInitDetails = initDebugEnv && std::string(initDebugEnv) == "1";
    mbFinished = false;

    while(1)
    {
        // Tracking will see that Local Mapping is busy
        SetAcceptKeyFrames(false);

        // Check if there are keyframes in the queue
        if(CheckNewKeyFrames() && !mbBadImu)
        {
#ifdef REGISTER_TIMES
            double timeLBA_ms = 0;
            double timeKFCulling_ms = 0;

            std::chrono::steady_clock::time_point time_StartProcessKF = std::chrono::steady_clock::now();
#endif
            // BoW conversion and insertion in Map
            ProcessNewKeyFrame();
#ifdef REGISTER_TIMES
            std::chrono::steady_clock::time_point time_EndProcessKF = std::chrono::steady_clock::now();

            double timeProcessKF = std::chrono::duration_cast<std::chrono::duration<double,std::milli> >(time_EndProcessKF - time_StartProcessKF).count();
            vdKFInsert_ms.push_back(timeProcessKF);
#endif

            // Check recent MapPoints
            MapPointCulling();
#ifdef REGISTER_TIMES
            std::chrono::steady_clock::time_point time_EndMPCulling = std::chrono::steady_clock::now();

            double timeMPCulling = std::chrono::duration_cast<std::chrono::duration<double,std::milli> >(time_EndMPCulling - time_EndProcessKF).count();
            vdMPCulling_ms.push_back(timeMPCulling);
#endif

            // Triangulate new MapPoints
            CreateNewMapPoints();

            mbAbortBA = false;

            if(!CheckNewKeyFrames())
            {
                // Find more matches in neighbor keyframes and fuse point duplications
                SearchInNeighbors();
            }

#ifdef REGISTER_TIMES
            std::chrono::steady_clock::time_point time_EndMPCreation = std::chrono::steady_clock::now();

            double timeMPCreation = std::chrono::duration_cast<std::chrono::duration<double,std::milli> >(time_EndMPCreation - time_EndMPCulling).count();
            vdMPCreation_ms.push_back(timeMPCreation);
#endif

            bool b_doneLBA = false;
            int num_FixedKF_BA = 0;
            int num_OptKF_BA = 0;
            int num_MPs_BA = 0;
            int num_edges_BA = 0;

            if(!CheckNewKeyFrames() && !stopRequested())
            {
                if(mpAtlas->KeyFramesInMap()>2)
                {

                    if(mbInertial && mpCurrentKeyFrame->GetMap()->isImuInitialized())
                    {
                        const float dist1 =
                            (mpCurrentKeyFrame->mPrevKF->GetCameraCenter() -
                         mpCurrentKeyFrame->GetCameraCenter()).norm();

                    const float dist2 =
                        (mpCurrentKeyFrame->mPrevKF->mPrevKF->GetCameraCenter() -
                         mpCurrentKeyFrame->mPrevKF->GetCameraCenter()).norm();

                    const float dist = dist1 + dist2;

                    const double dt =
                        mpCurrentKeyFrame->mTimeStamp -
                        mpCurrentKeyFrame->mPrevKF->mTimeStamp;

                    const bool countsForInit = dist > 0.05f;

                    if(countsForInit)
                        mTinit += dt;

                    if(logImuInitDetails)
                    {
                        cout << "[IMU INIT DBG]"
                         << " KF=" << mpCurrentKeyFrame->mnId
                         << " dt=" << dt
                         << " d1=" << dist1
                         << " d2=" << dist2
                         << " dist=" << dist
                         << " counts=" << countsForInit
                         << " mTinit=" << mTinit
                         << " BA1=" << mpCurrentKeyFrame->GetMap()->GetIniertialBA1()
                         << " BA2=" << mpCurrentKeyFrame->GetMap()->GetIniertialBA2()
                         << " inliers=" << mpTracker->GetMatchesInliers()
                         << endl;
                    }
                        if(!mpCurrentKeyFrame->GetMap()->GetIniertialBA2())
                        {
                            if((mTinit<10.f) && (dist<0.02))
                            {
                                cout << "[IMU INIT RESET]"
                                     << " KF=" << mpCurrentKeyFrame->mnId
                                     << " dist=" << dist
                                     << " mTinit=" << mTinit
                                     << " (reset condition: mTinit < 10 && dist < 0.02)"
                                     << endl;
                                unique_lock<mutex> lock(mMutexReset);
                                mbResetRequestedActiveMap = true;
                                mpMapToReset = mpCurrentKeyFrame->GetMap();
                                mbBadImu = true;
                            }
                        }

                        bool bLarge = ((mpTracker->GetMatchesInliers()>75)&&mbMonocular)||((mpTracker->GetMatchesInliers()>100)&&!mbMonocular);
                        Optimizer::LocalInertialBA(mpCurrentKeyFrame, &mbAbortBA, mpCurrentKeyFrame->GetMap(),num_FixedKF_BA,num_OptKF_BA,num_MPs_BA,num_edges_BA, bLarge, !mpCurrentKeyFrame->GetMap()->GetIniertialBA2());
                        b_doneLBA = true;
                    }
                    else
                    {
                        Optimizer::LocalBundleAdjustment(mpCurrentKeyFrame,&mbAbortBA, mpCurrentKeyFrame->GetMap(),num_FixedKF_BA,num_OptKF_BA,num_MPs_BA,num_edges_BA);
                        b_doneLBA = true;
                    }

                }
#ifdef REGISTER_TIMES
                std::chrono::steady_clock::time_point time_EndLBA = std::chrono::steady_clock::now();

                if(b_doneLBA)
                {
                    timeLBA_ms = std::chrono::duration_cast<std::chrono::duration<double,std::milli> >(time_EndLBA - time_EndMPCreation).count();
                    vdLBA_ms.push_back(timeLBA_ms);

                    nLBA_exec += 1;
                    if(mbAbortBA)
                    {
                        nLBA_abort += 1;
                    }
                    vnLBA_edges.push_back(num_edges_BA);
                    vnLBA_KFopt.push_back(num_OptKF_BA);
                    vnLBA_KFfixed.push_back(num_FixedKF_BA);
                    vnLBA_MPs.push_back(num_MPs_BA);
                }

#endif

                // Initialize IMU here
                if(!mpCurrentKeyFrame->GetMap()->isImuInitialized() && mbInertial)
                {
                    if (mbMonocular)
                        InitializeIMU(1e2, 1e10, true);
                    else
                        InitializeIMU(1e2, 1e5, true);
                }


                // Check redundant local Keyframes
                KeyFrameCulling();

#ifdef REGISTER_TIMES
                std::chrono::steady_clock::time_point time_EndKFCulling = std::chrono::steady_clock::now();

                timeKFCulling_ms = std::chrono::duration_cast<std::chrono::duration<double,std::milli> >(time_EndKFCulling - time_EndLBA).count();
                vdKFCulling_ms.push_back(timeKFCulling_ms);
#endif

                // Project option (IMU.VIBA2MinTurning): VIBA 2 may come later
                // than upstream, also after the 50 s limit. The scale
                // refinements, which follow VIBA 2 in upstream, wait with it.
                const bool bBA2Waits = mbInertial && WaitsForTurningBeforeBA2();
                const bool bBA2Late = mbInertial && mpTracker->Viba2MinTurning() > 0.f &&
                        mpCurrentKeyFrame->GetMap()->GetIniertialBA1() &&
                        !mpCurrentKeyFrame->GetMap()->GetIniertialBA2();

                if ((mTinit<50.0f || bBA2Late) && mbInertial)
                {
                    if(mpCurrentKeyFrame->GetMap()->isImuInitialized() && mpTracker->mState==Tracking::OK) // Enter here everytime local-mapping is called
                    {
                        if(!mpCurrentKeyFrame->GetMap()->GetIniertialBA1()){
                            if (mTinit>5.0f)
                            {
                                cout << "start VIBA 1" << endl;
                                mpCurrentKeyFrame->GetMap()->SetIniertialBA1();
                                if (mbMonocular)
                                    InitializeIMU(1.f, 1e5, true);
                                else
                                    InitializeIMU(1.f, 1e5, true);

                                mfNextWindowedBA = mTinit + mpTracker->WindowedBAInterval();

                                cout << "end VIBA 1" << endl;
                            }
                        }
                        else if(!mpCurrentKeyFrame->GetMap()->GetIniertialBA2()){
                            if (mTinit>15.0f && !bBA2Waits){
                                cout << "start VIBA 2" << endl;
                                mpCurrentKeyFrame->GetMap()->SetIniertialBA2();

                                // Project option (IMU.VIBA2AccBiasSigma):
                                // upstream uses no bias prior here. On a
                                // straight road VIBA 2 can then tilt the map
                                // and hide the tilt behind a false bias; the
                                // two no longer cancel after a turn.
                                const float priorA = mpTracker->Viba2AccBiasInformation();
                                InitializeIMU(0.f, priorA, true);

                                mfNextLifetimeRefinement = mTinit + mpTracker->LifetimeRefinementInterval();
                                mfNextWindowedBA = mTinit + mpTracker->WindowedBAInterval();

                                cout << "end VIBA 2" << endl;
                            }
                        }

                        // scale refinement
                        if (!bBA2Waits &&
                                mpTracker->LifetimeRefinementMode() == Tracking::LIFETIME_REFINEMENT_OFF &&
                                ((mpAtlas->KeyFramesInMap())<=200) &&
                                ((mTinit>25.0f && mTinit<25.5f)||
                                (mTinit>35.0f && mTinit<35.5f)||
                                (mTinit>45.0f && mTinit<45.5f)||
                                (mTinit>55.0f && mTinit<55.5f)||
                                (mTinit>65.0f && mTinit<65.5f)||
                                (mTinit>75.0f && mTinit<75.5f))){
                            if (mbMonocular)
                                ScaleRefinement();
                        }
                    }
                }

                if (mbInertial && mbMonocular)
                {
                    LifetimeRefinement();
                    WindowedInertialRefinement();
                }
            }

#ifdef REGISTER_TIMES
            vdLBASync_ms.push_back(timeKFCulling_ms);
            vdKFCullingSync_ms.push_back(timeKFCulling_ms);
#endif

            mpLoopCloser->InsertKeyFrame(mpCurrentKeyFrame);

#ifdef REGISTER_TIMES
            std::chrono::steady_clock::time_point time_EndLocalMap = std::chrono::steady_clock::now();

            double timeLocalMap = std::chrono::duration_cast<std::chrono::duration<double,std::milli> >(time_EndLocalMap - time_StartProcessKF).count();
            vdLMTotal_ms.push_back(timeLocalMap);
#endif
        }
        else if(Stop() && !mbBadImu)
        {
            // Safe area to stop
            while(isStopped() && !CheckFinish())
            {
                usleep(3000);
            }
            if(CheckFinish())
                break;
        }

        ResetIfRequested();
        RollBackImuIfRequested();

        // Tracking will see that Local Mapping is busy
        SetAcceptKeyFrames(true);

        if(CheckFinish())
            break;

        usleep(3000);
    }

    WaitForWindowedBA();
    SetFinish();
}

void LocalMapping::InsertKeyFrame(KeyFrame *pKF)
{
    unique_lock<mutex> lock(mMutexNewKFs);
    mlNewKeyFrames.push_back(pKF);
    mbAbortBA=true;
}


bool LocalMapping::CheckNewKeyFrames()
{
    unique_lock<mutex> lock(mMutexNewKFs);
    return(!mlNewKeyFrames.empty());
}

bool LocalMapping::CheckNewKeyFramesOfMap(Map* pMap)
{
    unique_lock<mutex> lock(mMutexNewKFs);
    return !mlNewKeyFrames.empty() && mlNewKeyFrames.front()->GetMap() == pMap;
}

bool LocalMapping::IsTrackingMap(Map* pMap)
{
    return mpAtlas->GetCurrentMap() == pMap;
}

void LocalMapping::ProcessNewKeyFrame()
{
    {
        unique_lock<mutex> lock(mMutexNewKFs);
        mpCurrentKeyFrame = mlNewKeyFrames.front();
        mlNewKeyFrames.pop_front();
    }

    // Compute Bags of Words structures
    mpCurrentKeyFrame->ComputeBoW();

    // Associate MapPoints to the new keyframe and update normal and descriptor
    const vector<MapPoint*> vpMapPointMatches = mpCurrentKeyFrame->GetMapPointMatches();

    for(size_t i=0; i<vpMapPointMatches.size(); i++)
    {
        MapPoint* pMP = vpMapPointMatches[i];
        if(pMP)
        {
            if(!pMP->isBad())
            {
                if(!pMP->IsInKeyFrame(mpCurrentKeyFrame))
                {
                    pMP->AddObservation(mpCurrentKeyFrame, i);
                    pMP->UpdateNormalAndDepth();
                    pMP->ComputeDistinctiveDescriptors();
                }
                else // this can only happen for new stereo points inserted by the Tracking
                {
                    mlpRecentAddedMapPoints.push_back(pMP);
                }
            }
        }
    }

    // Update links in the Covisibility Graph
    mpCurrentKeyFrame->UpdateConnections();

    // Insert Keyframe in Map
    mpAtlas->AddKeyFrame(mpCurrentKeyFrame);
}

void LocalMapping::EmptyQueue()
{
    while(CheckNewKeyFrames())
        ProcessNewKeyFrame();
}

void LocalMapping::MapPointCulling()
{
    // Check Recent Added MapPoints
    list<MapPoint*>::iterator lit = mlpRecentAddedMapPoints.begin();
    const unsigned long int nCurrentKFid = mpCurrentKeyFrame->mnId;

    int nThObs;
    if(mbMonocular)
        nThObs = 2;
    else
        nThObs = 3;
    const int cnThObs = nThObs;

    int borrar = mlpRecentAddedMapPoints.size();

    while(lit!=mlpRecentAddedMapPoints.end())
    {
        MapPoint* pMP = *lit;

        if(pMP->isBad())
            lit = mlpRecentAddedMapPoints.erase(lit);
        else if(pMP->GetFoundRatio()<0.25f)
        {
            pMP->SetBadFlag();
            lit = mlpRecentAddedMapPoints.erase(lit);
        }
        else if(((int)nCurrentKFid-(int)pMP->mnFirstKFid)>=2 && pMP->Observations()<=cnThObs)
        {
            pMP->SetBadFlag();
            lit = mlpRecentAddedMapPoints.erase(lit);
        }
        else if(((int)nCurrentKFid-(int)pMP->mnFirstKFid)>=3)
            lit = mlpRecentAddedMapPoints.erase(lit);
        else
        {
            lit++;
            borrar--;
        }
    }
}


void LocalMapping::CreateNewMapPoints()
{
    // Retrieve neighbor keyframes in covisibility graph
    int nn = 10;
    // For stereo inertial case
    if(mbMonocular)
        nn=30;
    vector<KeyFrame*> vpNeighKFs = mpCurrentKeyFrame->GetBestCovisibilityKeyFrames(nn);

    if (mbInertial)
    {
        KeyFrame* pKF = mpCurrentKeyFrame;
        int count=0;
        while((vpNeighKFs.size()<=nn)&&(pKF->mPrevKF)&&(count++<nn))
        {
            vector<KeyFrame*>::iterator it = std::find(vpNeighKFs.begin(), vpNeighKFs.end(), pKF->mPrevKF);
            if(it==vpNeighKFs.end())
                vpNeighKFs.push_back(pKF->mPrevKF);
            pKF = pKF->mPrevKF;
        }
    }

    float th = 0.6f;

    ORBmatcher matcher(th,false);

    Sophus::SE3<float> sophTcw1 = mpCurrentKeyFrame->GetPose();
    Eigen::Matrix<float,3,4> eigTcw1 = sophTcw1.matrix3x4();
    Eigen::Matrix<float,3,3> Rcw1 = eigTcw1.block<3,3>(0,0);
    Eigen::Matrix<float,3,3> Rwc1 = Rcw1.transpose();
    Eigen::Vector3f tcw1 = sophTcw1.translation();
    Eigen::Vector3f Ow1 = mpCurrentKeyFrame->GetCameraCenter();

    const float &fx1 = mpCurrentKeyFrame->fx;
    const float &fy1 = mpCurrentKeyFrame->fy;
    const float &cx1 = mpCurrentKeyFrame->cx;
    const float &cy1 = mpCurrentKeyFrame->cy;
    const float &invfx1 = mpCurrentKeyFrame->invfx;
    const float &invfy1 = mpCurrentKeyFrame->invfy;

    const float ratioFactor = 1.5f*mpCurrentKeyFrame->mfScaleFactor;
    int countStereo = 0;
    int countStereoGoodProj = 0;
    int countStereoAttempt = 0;
    int totalStereoPts = 0;
    // Search matches with epipolar restriction and triangulate
    for(size_t i=0; i<vpNeighKFs.size(); i++)
    {
        if(i>0 && CheckNewKeyFrames())
            return;

        KeyFrame* pKF2 = vpNeighKFs[i];

        GeometricCamera* pCamera1 = mpCurrentKeyFrame->mpCamera, *pCamera2 = pKF2->mpCamera;

        // Check first that baseline is not too short
        Eigen::Vector3f Ow2 = pKF2->GetCameraCenter();
        Eigen::Vector3f vBaseline = Ow2-Ow1;
        const float baseline = vBaseline.norm();

        if(!mbMonocular)
        {
            if(baseline<pKF2->mb)
                continue;
        }
        else
        {
            const float medianDepthKF2 = pKF2->ComputeSceneMedianDepth(2);
            const float ratioBaselineDepth = baseline/medianDepthKF2;

            if(ratioBaselineDepth<0.01)
                continue;
        }

        // Search matches that fullfil epipolar constraint
        vector<pair<size_t,size_t> > vMatchedIndices;
        bool bCoarse = mbInertial && mpTracker->mState==Tracking::RECENTLY_LOST && mpCurrentKeyFrame->GetMap()->GetIniertialBA2();

        matcher.SearchForTriangulation(mpCurrentKeyFrame,pKF2,vMatchedIndices,false,bCoarse);

        Sophus::SE3<float> sophTcw2 = pKF2->GetPose();
        Eigen::Matrix<float,3,4> eigTcw2 = sophTcw2.matrix3x4();
        Eigen::Matrix<float,3,3> Rcw2 = eigTcw2.block<3,3>(0,0);
        Eigen::Matrix<float,3,3> Rwc2 = Rcw2.transpose();
        Eigen::Vector3f tcw2 = sophTcw2.translation();

        const float &fx2 = pKF2->fx;
        const float &fy2 = pKF2->fy;
        const float &cx2 = pKF2->cx;
        const float &cy2 = pKF2->cy;
        const float &invfx2 = pKF2->invfx;
        const float &invfy2 = pKF2->invfy;

        // Triangulate each match
        const int nmatches = vMatchedIndices.size();
        for(int ikp=0; ikp<nmatches; ikp++)
        {
            const int &idx1 = vMatchedIndices[ikp].first;
            const int &idx2 = vMatchedIndices[ikp].second;

            const cv::KeyPoint &kp1 = (mpCurrentKeyFrame -> NLeft == -1) ? mpCurrentKeyFrame->mvKeysUn[idx1]
                                                                         : (idx1 < mpCurrentKeyFrame -> NLeft) ? mpCurrentKeyFrame -> mvKeys[idx1]
                                                                                                               : mpCurrentKeyFrame -> mvKeysRight[idx1 - mpCurrentKeyFrame -> NLeft];
            const float kp1_ur=mpCurrentKeyFrame->mvuRight[idx1];
            bool bStereo1 = (!mpCurrentKeyFrame->mpCamera2 && kp1_ur>=0);
            const bool bRight1 = (mpCurrentKeyFrame -> NLeft == -1 || idx1 < mpCurrentKeyFrame -> NLeft) ? false
                                                                                                         : true;

            const cv::KeyPoint &kp2 = (pKF2 -> NLeft == -1) ? pKF2->mvKeysUn[idx2]
                                                            : (idx2 < pKF2 -> NLeft) ? pKF2 -> mvKeys[idx2]
                                                                                     : pKF2 -> mvKeysRight[idx2 - pKF2 -> NLeft];

            const float kp2_ur = pKF2->mvuRight[idx2];
            bool bStereo2 = (!pKF2->mpCamera2 && kp2_ur>=0);
            const bool bRight2 = (pKF2 -> NLeft == -1 || idx2 < pKF2 -> NLeft) ? false
                                                                               : true;

            if(mpCurrentKeyFrame->mpCamera2 && pKF2->mpCamera2){
                if(bRight1 && bRight2){
                    sophTcw1 = mpCurrentKeyFrame->GetRightPose();
                    Ow1 = mpCurrentKeyFrame->GetRightCameraCenter();

                    sophTcw2 = pKF2->GetRightPose();
                    Ow2 = pKF2->GetRightCameraCenter();

                    pCamera1 = mpCurrentKeyFrame->mpCamera2;
                    pCamera2 = pKF2->mpCamera2;
                }
                else if(bRight1 && !bRight2){
                    sophTcw1 = mpCurrentKeyFrame->GetRightPose();
                    Ow1 = mpCurrentKeyFrame->GetRightCameraCenter();

                    sophTcw2 = pKF2->GetPose();
                    Ow2 = pKF2->GetCameraCenter();

                    pCamera1 = mpCurrentKeyFrame->mpCamera2;
                    pCamera2 = pKF2->mpCamera;
                }
                else if(!bRight1 && bRight2){
                    sophTcw1 = mpCurrentKeyFrame->GetPose();
                    Ow1 = mpCurrentKeyFrame->GetCameraCenter();

                    sophTcw2 = pKF2->GetRightPose();
                    Ow2 = pKF2->GetRightCameraCenter();

                    pCamera1 = mpCurrentKeyFrame->mpCamera;
                    pCamera2 = pKF2->mpCamera2;
                }
                else{
                    sophTcw1 = mpCurrentKeyFrame->GetPose();
                    Ow1 = mpCurrentKeyFrame->GetCameraCenter();

                    sophTcw2 = pKF2->GetPose();
                    Ow2 = pKF2->GetCameraCenter();

                    pCamera1 = mpCurrentKeyFrame->mpCamera;
                    pCamera2 = pKF2->mpCamera;
                }
                eigTcw1 = sophTcw1.matrix3x4();
                Rcw1 = eigTcw1.block<3,3>(0,0);
                Rwc1 = Rcw1.transpose();
                tcw1 = sophTcw1.translation();

                eigTcw2 = sophTcw2.matrix3x4();
                Rcw2 = eigTcw2.block<3,3>(0,0);
                Rwc2 = Rcw2.transpose();
                tcw2 = sophTcw2.translation();
            }

            // Check parallax between rays
            Eigen::Vector3f xn1 = pCamera1->unprojectEig(kp1.pt);
            Eigen::Vector3f xn2 = pCamera2->unprojectEig(kp2.pt);

            Eigen::Vector3f ray1 = Rwc1 * xn1;
            Eigen::Vector3f ray2 = Rwc2 * xn2;
            const float cosParallaxRays = ray1.dot(ray2)/(ray1.norm() * ray2.norm());

            float cosParallaxStereo = cosParallaxRays+1;
            float cosParallaxStereo1 = cosParallaxStereo;
            float cosParallaxStereo2 = cosParallaxStereo;

            if(bStereo1)
                cosParallaxStereo1 = cos(2*atan2(mpCurrentKeyFrame->mb/2,mpCurrentKeyFrame->mvDepth[idx1]));
            else if(bStereo2)
                cosParallaxStereo2 = cos(2*atan2(pKF2->mb/2,pKF2->mvDepth[idx2]));

            if (bStereo1 || bStereo2) totalStereoPts++;
            
            cosParallaxStereo = min(cosParallaxStereo1,cosParallaxStereo2);

            Eigen::Vector3f x3D;

            bool goodProj = false;
            bool bPointStereo = false;
            if(cosParallaxRays<cosParallaxStereo && cosParallaxRays>0 && (bStereo1 || bStereo2 ||
                                                                          (cosParallaxRays<0.9996 && mbInertial) || (cosParallaxRays<0.9998 && !mbInertial)))
            {
                goodProj = GeometricTools::Triangulate(xn1, xn2, eigTcw1, eigTcw2, x3D);
                if(!goodProj)
                    continue;
            }
            else if(bStereo1 && cosParallaxStereo1<cosParallaxStereo2)
            {
                countStereoAttempt++;
                bPointStereo = true;
                goodProj = mpCurrentKeyFrame->UnprojectStereo(idx1, x3D);
            }
            else if(bStereo2 && cosParallaxStereo2<cosParallaxStereo1)
            {
                countStereoAttempt++;
                bPointStereo = true;
                goodProj = pKF2->UnprojectStereo(idx2, x3D);
            }
            else
            {
                continue; //No stereo and very low parallax
            }

            if(goodProj && bPointStereo)
                countStereoGoodProj++;

            if(!goodProj)
                continue;

            //Check triangulation in front of cameras
            float z1 = Rcw1.row(2).dot(x3D) + tcw1(2);
            if(z1<=0)
                continue;

            float z2 = Rcw2.row(2).dot(x3D) + tcw2(2);
            if(z2<=0)
                continue;

            //Check reprojection error in first keyframe
            const float &sigmaSquare1 = mpCurrentKeyFrame->mvLevelSigma2[kp1.octave];
            const float x1 = Rcw1.row(0).dot(x3D)+tcw1(0);
            const float y1 = Rcw1.row(1).dot(x3D)+tcw1(1);
            const float invz1 = 1.0/z1;

            if(!bStereo1)
            {
                cv::Point2f uv1 = pCamera1->project(cv::Point3f(x1,y1,z1));
                float errX1 = uv1.x - kp1.pt.x;
                float errY1 = uv1.y - kp1.pt.y;

                if((errX1*errX1+errY1*errY1)>5.991*sigmaSquare1)
                    continue;

            }
            else
            {
                float u1 = fx1*x1*invz1+cx1;
                float u1_r = u1 - mpCurrentKeyFrame->mbf*invz1;
                float v1 = fy1*y1*invz1+cy1;
                float errX1 = u1 - kp1.pt.x;
                float errY1 = v1 - kp1.pt.y;
                float errX1_r = u1_r - kp1_ur;
                if((errX1*errX1+errY1*errY1+errX1_r*errX1_r)>7.8*sigmaSquare1)
                    continue;
            }

            //Check reprojection error in second keyframe
            const float sigmaSquare2 = pKF2->mvLevelSigma2[kp2.octave];
            const float x2 = Rcw2.row(0).dot(x3D)+tcw2(0);
            const float y2 = Rcw2.row(1).dot(x3D)+tcw2(1);
            const float invz2 = 1.0/z2;
            if(!bStereo2)
            {
                cv::Point2f uv2 = pCamera2->project(cv::Point3f(x2,y2,z2));
                float errX2 = uv2.x - kp2.pt.x;
                float errY2 = uv2.y - kp2.pt.y;
                if((errX2*errX2+errY2*errY2)>5.991*sigmaSquare2)
                    continue;
            }
            else
            {
                float u2 = fx2*x2*invz2+cx2;
                float u2_r = u2 - mpCurrentKeyFrame->mbf*invz2;
                float v2 = fy2*y2*invz2+cy2;
                float errX2 = u2 - kp2.pt.x;
                float errY2 = v2 - kp2.pt.y;
                float errX2_r = u2_r - kp2_ur;
                if((errX2*errX2+errY2*errY2+errX2_r*errX2_r)>7.8*sigmaSquare2)
                    continue;
            }

            //Check scale consistency
            Eigen::Vector3f normal1 = x3D - Ow1;
            float dist1 = normal1.norm();

            Eigen::Vector3f normal2 = x3D - Ow2;
            float dist2 = normal2.norm();

            if(dist1==0 || dist2==0)
                continue;

            if(mbFarPoints && (dist1>=mThFarPoints||dist2>=mThFarPoints)) // MODIFICATION
                continue;

            const float ratioDist = dist2/dist1;
            const float ratioOctave = mpCurrentKeyFrame->mvScaleFactors[kp1.octave]/pKF2->mvScaleFactors[kp2.octave];

            if(ratioDist*ratioFactor<ratioOctave || ratioDist>ratioOctave*ratioFactor)
                continue;

            // Triangulation is succesfull
            MapPoint* pMP = new MapPoint(x3D, mpCurrentKeyFrame, mpAtlas->GetCurrentMap());
            if (bPointStereo)
                countStereo++;
            
            pMP->AddObservation(mpCurrentKeyFrame,idx1);
            pMP->AddObservation(pKF2,idx2);

            mpCurrentKeyFrame->AddMapPoint(pMP,idx1);
            pKF2->AddMapPoint(pMP,idx2);

            pMP->ComputeDistinctiveDescriptors();

            pMP->UpdateNormalAndDepth();

            mpAtlas->AddMapPoint(pMP);
            mlpRecentAddedMapPoints.push_back(pMP);
        }
    }    
}

void LocalMapping::SearchInNeighbors()
{
    // Retrieve neighbor keyframes
    int nn = 10;
    if(mbMonocular)
        nn=30;
    const vector<KeyFrame*> vpNeighKFs = mpCurrentKeyFrame->GetBestCovisibilityKeyFrames(nn);
    vector<KeyFrame*> vpTargetKFs;
    for(vector<KeyFrame*>::const_iterator vit=vpNeighKFs.begin(), vend=vpNeighKFs.end(); vit!=vend; vit++)
    {
        KeyFrame* pKFi = *vit;
        if(pKFi->isBad() || pKFi->mnFuseTargetForKF == mpCurrentKeyFrame->mnId)
            continue;
        vpTargetKFs.push_back(pKFi);
        pKFi->mnFuseTargetForKF = mpCurrentKeyFrame->mnId;
    }

    // Add some covisible of covisible
    // Extend to some second neighbors if abort is not requested
    for(int i=0, imax=vpTargetKFs.size(); i<imax; i++)
    {
        const vector<KeyFrame*> vpSecondNeighKFs = vpTargetKFs[i]->GetBestCovisibilityKeyFrames(20);
        for(vector<KeyFrame*>::const_iterator vit2=vpSecondNeighKFs.begin(), vend2=vpSecondNeighKFs.end(); vit2!=vend2; vit2++)
        {
            KeyFrame* pKFi2 = *vit2;
            if(pKFi2->isBad() || pKFi2->mnFuseTargetForKF==mpCurrentKeyFrame->mnId || pKFi2->mnId==mpCurrentKeyFrame->mnId)
                continue;
            vpTargetKFs.push_back(pKFi2);
            pKFi2->mnFuseTargetForKF=mpCurrentKeyFrame->mnId;
        }
        if (mbAbortBA)
            break;
    }

    // Extend to temporal neighbors
    if(mbInertial)
    {
        KeyFrame* pKFi = mpCurrentKeyFrame->mPrevKF;
        while(vpTargetKFs.size()<20 && pKFi)
        {
            if(pKFi->isBad() || pKFi->mnFuseTargetForKF==mpCurrentKeyFrame->mnId)
            {
                pKFi = pKFi->mPrevKF;
                continue;
            }
            vpTargetKFs.push_back(pKFi);
            pKFi->mnFuseTargetForKF=mpCurrentKeyFrame->mnId;
            pKFi = pKFi->mPrevKF;
        }
    }

    // Search matches by projection from current KF in target KFs
    ORBmatcher matcher;
    vector<MapPoint*> vpMapPointMatches = mpCurrentKeyFrame->GetMapPointMatches();
    for(vector<KeyFrame*>::iterator vit=vpTargetKFs.begin(), vend=vpTargetKFs.end(); vit!=vend; vit++)
    {
        KeyFrame* pKFi = *vit;

        matcher.Fuse(pKFi,vpMapPointMatches);
        if(pKFi->NLeft != -1) matcher.Fuse(pKFi,vpMapPointMatches,true);
    }


    if (mbAbortBA)
        return;

    // Search matches by projection from target KFs in current KF
    vector<MapPoint*> vpFuseCandidates;
    vpFuseCandidates.reserve(vpTargetKFs.size()*vpMapPointMatches.size());

    for(vector<KeyFrame*>::iterator vitKF=vpTargetKFs.begin(), vendKF=vpTargetKFs.end(); vitKF!=vendKF; vitKF++)
    {
        KeyFrame* pKFi = *vitKF;

        vector<MapPoint*> vpMapPointsKFi = pKFi->GetMapPointMatches();

        for(vector<MapPoint*>::iterator vitMP=vpMapPointsKFi.begin(), vendMP=vpMapPointsKFi.end(); vitMP!=vendMP; vitMP++)
        {
            MapPoint* pMP = *vitMP;
            if(!pMP)
                continue;
            if(pMP->isBad() || pMP->mnFuseCandidateForKF == mpCurrentKeyFrame->mnId)
                continue;
            pMP->mnFuseCandidateForKF = mpCurrentKeyFrame->mnId;
            vpFuseCandidates.push_back(pMP);
        }
    }

    matcher.Fuse(mpCurrentKeyFrame,vpFuseCandidates);
    if(mpCurrentKeyFrame->NLeft != -1) matcher.Fuse(mpCurrentKeyFrame,vpFuseCandidates,true);


    // Update points
    vpMapPointMatches = mpCurrentKeyFrame->GetMapPointMatches();
    for(size_t i=0, iend=vpMapPointMatches.size(); i<iend; i++)
    {
        MapPoint* pMP=vpMapPointMatches[i];
        if(pMP)
        {
            if(!pMP->isBad())
            {
                pMP->ComputeDistinctiveDescriptors();
                pMP->UpdateNormalAndDepth();
            }
        }
    }

    // Update connections in covisibility graph
    mpCurrentKeyFrame->UpdateConnections();
}

void LocalMapping::RequestStop()
{
    unique_lock<mutex> lock(mMutexStop);
    mbStopRequested = true;
    unique_lock<mutex> lock2(mMutexNewKFs);
    mbAbortBA = true;
}

bool LocalMapping::Stop()
{
    unique_lock<mutex> lock(mMutexStop);
    if(mbStopRequested && !mbNotStop)
    {
        mbStopped = true;
        cout << "Local Mapping STOP" << endl;
        return true;
    }

    return false;
}

bool LocalMapping::isStopped()
{
    unique_lock<mutex> lock(mMutexStop);
    return mbStopped;
}

bool LocalMapping::stopRequested()
{
    unique_lock<mutex> lock(mMutexStop);
    return mbStopRequested;
}

void LocalMapping::Release()
{
    unique_lock<mutex> lock(mMutexStop);
    unique_lock<mutex> lock2(mMutexFinish);
    if(mbFinished)
        return;
    mbStopped = false;
    mbStopRequested = false;
    for(list<KeyFrame*>::iterator lit = mlNewKeyFrames.begin(), lend=mlNewKeyFrames.end(); lit!=lend; lit++)
        delete *lit;
    mlNewKeyFrames.clear();

    cout << "Local Mapping RELEASE" << endl;
}

bool LocalMapping::AcceptKeyFrames()
{
    unique_lock<mutex> lock(mMutexAccept);
    return mbAcceptKeyFrames;
}

void LocalMapping::SetAcceptKeyFrames(bool flag)
{
    unique_lock<mutex> lock(mMutexAccept);
    mbAcceptKeyFrames=flag;
}

bool LocalMapping::SetNotStop(bool flag)
{
    unique_lock<mutex> lock(mMutexStop);

    if(flag && mbStopped)
        return false;

    mbNotStop = flag;

    return true;
}

void LocalMapping::InterruptBA()
{
    mbAbortBA = true;
}

void LocalMapping::KeyFrameCulling()
{
    // Check redundant keyframes (only local keyframes)
    // A keyframe is considered redundant if the 90% of the MapPoints it sees, are seen
    // in at least other 3 keyframes (in the same or finer scale)
    // We only consider close stereo points
    const int Nd = 21;
    mpCurrentKeyFrame->UpdateBestCovisibles();
    vector<KeyFrame*> vpLocalKeyFrames = mpCurrentKeyFrame->GetVectorCovisibleKeyFrames();

    float redundant_th;
    if(!mbInertial)
        redundant_th = 0.9;
    else if (mbMonocular)
        redundant_th = 0.9;
    else
        redundant_th = 0.5;

    const bool bInitImu = mpAtlas->isImuInitialized();
    int count=0;

    // Compoute last KF from optimizable window:
    unsigned int last_ID;
    if (mbInertial)
    {
        int count = 0;
        KeyFrame* aux_KF = mpCurrentKeyFrame;
        while(count<Nd && aux_KF->mPrevKF)
        {
            aux_KF = aux_KF->mPrevKF;
            count++;
        }
        last_ID = aux_KF->mnId;
    }



    for(vector<KeyFrame*>::iterator vit=vpLocalKeyFrames.begin(), vend=vpLocalKeyFrames.end(); vit!=vend; vit++)
    {
        count++;
        KeyFrame* pKF = *vit;

        if((pKF->mnId==pKF->GetMap()->GetInitKFid()) || pKF->isBad())
            continue;
        const vector<MapPoint*> vpMapPoints = pKF->GetMapPointMatches();

        int nObs = 3;
        const int thObs=nObs;
        int nRedundantObservations=0;
        int nMPs=0;
        for(size_t i=0, iend=vpMapPoints.size(); i<iend; i++)
        {
            MapPoint* pMP = vpMapPoints[i];
            if(pMP)
            {
                if(!pMP->isBad())
                {
                    if(!mbMonocular)
                    {
                        if(pKF->mvDepth[i]>pKF->mThDepth || pKF->mvDepth[i]<0)
                            continue;
                    }

                    nMPs++;
                    if(pMP->Observations()>thObs)
                    {
                        const int &scaleLevel = (pKF -> NLeft == -1) ? pKF->mvKeysUn[i].octave
                                                                     : (i < pKF -> NLeft) ? pKF -> mvKeys[i].octave
                                                                                          : pKF -> mvKeysRight[i].octave;
                        const map<KeyFrame*, tuple<int,int>> observations = pMP->GetObservations();
                        int nObs=0;
                        for(map<KeyFrame*, tuple<int,int>>::const_iterator mit=observations.begin(), mend=observations.end(); mit!=mend; mit++)
                        {
                            KeyFrame* pKFi = mit->first;
                            if(pKFi==pKF)
                                continue;
                            tuple<int,int> indexes = mit->second;
                            int leftIndex = get<0>(indexes), rightIndex = get<1>(indexes);
                            int scaleLeveli = -1;
                            if(pKFi -> NLeft == -1)
                                scaleLeveli = pKFi->mvKeysUn[leftIndex].octave;
                            else {
                                if (leftIndex != -1) {
                                    scaleLeveli = pKFi->mvKeys[leftIndex].octave;
                                }
                                if (rightIndex != -1) {
                                    int rightLevel = pKFi->mvKeysRight[rightIndex - pKFi->NLeft].octave;
                                    scaleLeveli = (scaleLeveli == -1 || scaleLeveli > rightLevel) ? rightLevel
                                                                                                  : scaleLeveli;
                                }
                            }

                            if(scaleLeveli<=scaleLevel+1)
                            {
                                nObs++;
                                if(nObs>thObs)
                                    break;
                            }
                        }
                        if(nObs>thObs)
                        {
                            nRedundantObservations++;
                        }
                    }
                }
            }
        }

        if(nRedundantObservations>redundant_th*nMPs)
        {
            if (mbInertial)
            {
                if (mpAtlas->KeyFramesInMap()<=Nd)
                    continue;

                if(pKF->mnId>(mpCurrentKeyFrame->mnId-2))
                    continue;

                if(pKF->mPrevKF && pKF->mNextKF)
                {
                    const float t = pKF->mNextKF->mTimeStamp-pKF->mPrevKF->mTimeStamp;

                    if((bInitImu && (pKF->mnId<last_ID) && t<3.) || (t<0.5))
                    {
                        pKF->mNextKF->mpImuPreintegrated->MergePrevious(pKF->mpImuPreintegrated);
                        pKF->mNextKF->mPrevKF = pKF->mPrevKF;
                        pKF->mPrevKF->mNextKF = pKF->mNextKF;
                        pKF->mNextKF = NULL;
                        pKF->mPrevKF = NULL;
                        pKF->SetBadFlag();
                    }
                    else if(!mpCurrentKeyFrame->GetMap()->GetIniertialBA2() && ((pKF->GetImuPosition()-pKF->mPrevKF->GetImuPosition()).norm()<0.02) && (t<3))
                    {
                        pKF->mNextKF->mpImuPreintegrated->MergePrevious(pKF->mpImuPreintegrated);
                        pKF->mNextKF->mPrevKF = pKF->mPrevKF;
                        pKF->mPrevKF->mNextKF = pKF->mNextKF;
                        pKF->mNextKF = NULL;
                        pKF->mPrevKF = NULL;
                        pKF->SetBadFlag();
                    }
                }
            }
            else
            {
                pKF->SetBadFlag();
            }
        }
        if((count > 20 && mbAbortBA) || count>100)
        {
            break;
        }
    }
}

void LocalMapping::RequestReset()
{
    {
        unique_lock<mutex> lock(mMutexReset);
        cout << "LM: Map reset recieved" << endl;
        mbResetRequested = true;
    }
    cout << "LM: Map reset, waiting..." << endl;

    while(1)
    {
        {
            unique_lock<mutex> lock2(mMutexReset);
            if(!mbResetRequested)
                break;
        }
        usleep(3000);
    }
    cout << "LM: Map reset, Done!!!" << endl;
}

void LocalMapping::RequestResetActiveMap(Map* pMap)
{
    {
        unique_lock<mutex> lock(mMutexReset);
        cout << "LM: Active map reset recieved" << endl;
        mbResetRequestedActiveMap = true;
        mpMapToReset = pMap;
    }
    cout << "LM: Active map reset, waiting..." << endl;

    while(1)
    {
        {
            unique_lock<mutex> lock2(mMutexReset);
            if(!mbResetRequestedActiveMap)
                break;
        }
        usleep(3000);
    }
    cout << "LM: Active map reset, Done!!!" << endl;
}

void LocalMapping::ResetIfRequested()
{
    bool executed_reset = false;
    {
        unique_lock<mutex> lock(mMutexReset);
        if(mbResetRequested)
        {
            executed_reset = true;

            cout << "LM: Reseting Atlas in Local Mapping..." << endl;
            mlNewKeyFrames.clear();
            mlpRecentAddedMapPoints.clear();
            mbResetRequested = false;
            mbResetRequestedActiveMap = false;

            // Inertial parameters
            mTinit = 0.f;
            mbNotBA2 = true;
            mbNotBA1 = true;
            mbBadImu=false;

            mIdxInit=0;

            cout << "LM: End reseting Local Mapping..." << endl;
        }

        if(mbResetRequestedActiveMap) {
            executed_reset = true;
            cout << "LM: Reseting current map in Local Mapping..." << endl;
            mlNewKeyFrames.clear();
            mlpRecentAddedMapPoints.clear();

            // Inertial parameters
            mTinit = 0.f;
            mbNotBA2 = true;
            mbNotBA1 = true;
            mbBadImu=false;

            mbResetRequested = false;
            mbResetRequestedActiveMap = false;
            cout << "LM: End reseting Local Mapping..." << endl;
        }
    }
    if(executed_reset)
        cout << "LM: Reset free the mutex" << endl;

}

void LocalMapping::RequestFinish()
{
    unique_lock<mutex> lock(mMutexFinish);
    mbFinishRequested = true;
}

bool LocalMapping::CheckFinish()
{
    unique_lock<mutex> lock(mMutexFinish);
    return mbFinishRequested;
}

void LocalMapping::SetFinish()
{
    unique_lock<mutex> lock(mMutexFinish);
    mbFinished = true;    
    unique_lock<mutex> lock2(mMutexStop);
    mbStopped = true;
}

bool LocalMapping::isFinished()
{
    unique_lock<mutex> lock(mMutexFinish);
    return mbFinished;
}

float LocalMapping::GravityFreeAccelerationRms(const std::vector<KeyFrame*>& vpKF, const Eigen::Matrix3d& Rwg)
{
    const Eigen::Vector3f gravity = Rwg.cast<float>() * Eigen::Vector3f(0.f, 0.f, -IMU::GRAVITY_VALUE);
    const std::set<KeyFrame*> sKF(vpKF.begin(), vpKF.end());

    float sumSquares = 0.f;
    int n = 0;
    for(KeyFrame* pKF : vpKF)
    {
        if(!pKF->mPrevKF || !sKF.count(pKF->mPrevKF) || !pKF->mpImuPreintegrated)
            continue;

        IMU::Preintegrated* pPreint = pKF->mpImuPreintegrated;
        if(pPreint->dT <= 0.f)
            continue;

        // v_j - v_i = R_wi * dV + g * dT, so the mean acceleration is:
        const Eigen::Vector3f acceleration =
            pKF->mPrevKF->GetImuRotation() * pPreint->GetUpdatedDeltaVelocity() / pPreint->dT + gravity;

        sumSquares += acceleration.squaredNorm();
        ++n;
    }

    return n > 0 ? std::sqrt(sumSquares / n) : 0.f;
}

std::vector<KeyFrame*> LocalMapping::RecentKeyFrames(const std::vector<KeyFrame*>& vpKF, float length)
{
    std::vector<KeyFrame*> recent;
    if(vpKF.empty())
        return recent;

    const double newest = vpKF.back()->mTimeStamp;
    for(KeyFrame* pKF : vpKF)
        if(newest - pKF->mTimeStamp <= length)
            recent.push_back(pKF);

    return recent;
}

float LocalMapping::ImuExcitation(const std::vector<KeyFrame*>& vpKF)
{
    // The first keyframe's preintegration ends at the map's first keyframe
    // and is skipped.
    std::vector<Eigen::Vector3f> meanSpecificForces;
    for(size_t i = 1; i < vpKF.size(); ++i)
    {
        IMU::Preintegrated* pPreint = vpKF[i]->mpImuPreintegrated;
        if(!pPreint || pPreint->dT <= 0.f)
            continue;

        meanSpecificForces.push_back(pPreint->GetOriginalDeltaVelocity() / pPreint->dT);
    }

    const size_t n = meanSpecificForces.size();
    if(n < 2)
        return 0.f;

    Eigen::Vector3f mean = Eigen::Vector3f::Zero();
    for(const Eigen::Vector3f& a : meanSpecificForces)
        mean += a;
    mean /= static_cast<float>(n);

    float sumSquares = 0.f;
    for(const Eigen::Vector3f& a : meanSpecificForces)
        sumSquares += (a - mean).squaredNorm();

    return std::sqrt(sumSquares / static_cast<float>(n - 1));
}

bool LocalMapping::ThinKeyFramesForImuInit(std::vector<KeyFrame*>& vpKF, float interval,
                                           int nMinKF, float minTime)
{
    const size_t N = vpKF.size();
    if(N < 3)
        return false;

    // Keep the first keyframe, then every keyframe at least `interval` after
    // the last kept one. The newest two are always kept: tracking may still
    // reference them (KeyFrameCulling skips them for the same reason).
    std::vector<bool> keep(N, false);
    keep[0] = true;
    double lastKept = vpKF[0]->mTimeStamp;
    for(size_t i = 1; i < N; ++i)
    {
        const bool newest = i + 2 >= N;
        if(newest || vpKF[i]->mTimeStamp - lastKept >= interval)
        {
            keep[i] = true;
            lastKept = vpKF[i]->mTimeStamp;
        }
    }

    std::vector<KeyFrame*> kept;
    for(size_t i = 0; i < N; ++i)
        if(keep[i])
            kept.push_back(vpKF[i]);

    const double span = kept.back()->mTimeStamp - kept.front()->mTimeStamp;
    if(static_cast<int>(kept.size()) < nMinKF || span < minTime)
        return false;

    // Remove the others as KeyFrameCulling does for inertial maps: merge the
    // IMU preintegration into the next keyframe and relink the chain.
    int removed = 0;
    int pointsLost = 0;
    for(size_t i = 0; i < N; ++i)
    {
        KeyFrame* pKF = vpKF[i];
        if(keep[i] || !pKF->mPrevKF || !pKF->mNextKF)
            continue;

        std::vector<MapPoint*> points;
        for(MapPoint* pMP : pKF->GetMapPointMatches())
            if(pMP && !pMP->isBad())
                points.push_back(pMP);

        pKF->mNextKF->mpImuPreintegrated->MergePrevious(pKF->mpImuPreintegrated);
        pKF->mNextKF->mPrevKF = pKF->mPrevKF;
        pKF->mPrevKF->mNextKF = pKF->mNextKF;
        pKF->mNextKF = NULL;
        pKF->mPrevKF = NULL;
        pKF->SetBadFlag();
        ++removed;

        for(MapPoint* pMP : points)
            if(pMP->isBad())
                ++pointsLost;
    }

    cout << "[IMU THIN] before=" << N << " kept=" << kept.size() << " removed=" << removed
         << " span=" << span << " points_lost=" << pointsLost << endl;

    vpKF = kept;
    return true;
}

namespace
{

// Scale change made by a full BA that has not been applied yet: the length of
// the path through the newest optimized keyframes (temporal order) after the
// BA divided by the length before it.
float ScaleChangeOfBA(const vector<KeyFrame*>& vpKF, unsigned long nBAId)
{
    const size_t nMaxKFs = 10;

    vector<KeyFrame*> vpNewest;
    for(auto it = vpKF.rbegin(); it != vpKF.rend() && vpNewest.size() < nMaxKFs; ++it)
    {
        KeyFrame* pKF = *it;
        if(!pKF->isBad() && pKF->mnBAGlobalForKF == nBAId)
            vpNewest.push_back(pKF);
    }

    float lengthBefore = 0.f;
    float lengthAfter = 0.f;
    for(size_t i = 1; i < vpNewest.size(); ++i)
    {
        KeyFrame* pKF1 = vpNewest[i - 1];
        KeyFrame* pKF2 = vpNewest[i];
        lengthBefore += (pKF1->GetCameraCenter() - pKF2->GetCameraCenter()).norm();
        lengthAfter += (pKF1->mTcwGBA.inverse().translation() - pKF2->mTcwGBA.inverse().translation()).norm();
    }

    const float scale = lengthAfter / lengthBefore;
    const bool bValid = lengthBefore > 0.f && std::isfinite(scale) && scale > 0.f;
    return bValid ? scale : 1.f;
}

} // namespace

void LocalMapping::InitializeIMU(float priorG, float priorA, bool bFIBA)
{
    if (mbResetRequested)
        return;

    DiscardWindowedBA();

    // Project fix: everything below works on the map of the keyframe that
    // triggered the initialization. Tracking may create a new map while the
    // optimizations run (upstream looked up mpAtlas->GetCurrentMap() at each
    // step and then corrected the new map instead of the optimized one).
    Map* pMap = mpCurrentKeyFrame->GetMap();

    float minTime;
    int nMinKF;
    if (mbMonocular)
    {
        minTime = 2.0;
        nMinKF = 10;
    }
    else
    {
        minTime = 1.0;
        nMinKF = 10;
    }


    if(pMap->KeyFramesInMap()<nMinKF)
        return;

    // Retrieve all keyframe in temporal order
    list<KeyFrame*> lpKF;
    KeyFrame* pKF = mpCurrentKeyFrame;
    while(pKF->mPrevKF)
    {
        lpKF.push_front(pKF);
        pKF = pKF->mPrevKF;
    }
    lpKF.push_front(pKF);
    vector<KeyFrame*> vpKF(lpKF.begin(),lpKF.end());

    if(vpKF.size()<nMinKF)
        return;

    mFirstTs=vpKF.front()->mTimeStamp;
    if(mpCurrentKeyFrame->mTimeStamp-mFirstTs<minTime)
        return;

    const bool bFirstInit = !pMap->isImuInitialized();

    // Project option: the first initialization estimates gravity, scale and
    // biases from the most recent keyframes only (vpWindow), so monocular
    // scale drift over a long visual-only map does not enter the
    // single-scale fit. vpKF keeps the whole chain, which is scaled and
    // refined by the full inertial BA as in upstream. Empty = whole map.
    std::vector<KeyFrame*> vpWindow;
    const bool bGate = mpTracker->InitScaleGate();
    const float windowLength = bGate ? mpTracker->InitGateWindow() : mpTracker->PreInitWindow();
    if(bFirstInit && windowLength > 0.f)
    {
        vpWindow = RecentKeyFrames(vpKF, windowLength);

        const double windowSpan = vpWindow.back()->mTimeStamp - vpWindow.front()->mTimeStamp;
        if(static_cast<int>(vpWindow.size()) < nMinKF || windowSpan < minTime)
            return;
    }

    // Project option (IMU.InitScaleGate): a gated attempt is made at most
    // once every InitGateInterval seconds of a map, since it solves a
    // visual-inertial BA.
    if(bGate && bFirstInit)
    {
        const double windowSpan = vpWindow.back()->mTimeStamp - vpWindow.front()->mTimeStamp;
        if(windowSpan < mpTracker->InitGateMinSpan())
            return;

        if(pMap != mpScaleGateMap)
        {
            mpScaleGateMap = pMap;
            mdNextScaleGate = 0.0;
        }
        if(mpCurrentKeyFrame->mTimeStamp < mdNextScaleGate)
            return;
        mdNextScaleGate = mpCurrentKeyFrame->mTimeStamp + mpTracker->InitGateInterval();
    }

    // With the gate, only the keyframes of the accepted window carry IMU
    // terms (bImu); older ones stay visual-only. The later inertial-only
    // optimizations (VIBA 1 and 2) use those keyframes only.
    if(bGate && !bFirstInit)
    {
        for(KeyFrame* pKFi : vpKF)
        {
            if(pKFi->bImu)
                vpWindow.push_back(pKFi);
        }
        if(vpWindow.size() == vpKF.size())
            vpWindow.clear();
    }
    const bool bWindowed = !vpWindow.empty();
    std::vector<KeyFrame*>& vpInitKF = bWindowed ? vpWindow : vpKF;

    // Project option: postpone the first IMU initialization while the motion
    // gives too little excitation to observe scale and gravity. The visual
    // map keeps growing and the check is repeated at the next keyframe.
    const float minExcitation = mpTracker->PreInitMinExcitation();
    if(minExcitation > 0.f && bFirstInit)
    {
        const float excitation = ImuExcitation(vpInitKF);
        const bool enough = excitation >= minExcitation;

        cout << "[IMU EXCITATION] KFs=" << vpInitKF.size()
             << " span=" << vpInitKF.back()->mTimeStamp - vpInitKF.front()->mTimeStamp
             << " map_span=" << mpCurrentKeyFrame->mTimeStamp - mFirstTs
             << " excitation=" << excitation
             << " threshold=" << minExcitation
             << (enough ? " -> initialize" : " -> wait") << endl;

        if(!enough)
            return;
    }

    // Project option: keyframes inserted on visual criteria before IMU
    // initialization make the chain denser than the upstream 0.25 s timer.
    // Restore that spacing before the first initialization (only inside
    // the window, when one is used).
    const float thinInterval = mpTracker->PreInitThinInterval();
    if(thinInterval > 0.f && bFirstInit)
    {
        if(!ThinKeyFramesForImuInit(vpInitKF, thinInterval, nMinKF, minTime))
            return;

        if(bWindowed)
        {
            // Drop the keyframes the thinning removed from the whole chain.
            vpKF.erase(std::remove_if(vpKF.begin(), vpKF.end(),
                                      [](KeyFrame* pKF) { return pKF->isBad(); }),
                       vpKF.end());
        }
        lpKF.assign(vpKF.begin(), vpKF.end());
    }

    if(bWindowed)
    {
        // The refinement timers (VIBA 1 at 5 s, VIBA 2 at 15 s) count from
        // the start of the window used for this initialization.
        mFirstTs = vpWindow.front()->mTimeStamp;
        cout << "[IMU WINDOW] map_KFs=" << vpKF.size() << " window_KFs=" << vpWindow.size()
             << " window_span=" << vpWindow.back()->mTimeStamp - vpWindow.front()->mTimeStamp
             << " map_span=" << vpKF.back()->mTimeStamp - vpKF.front()->mTimeStamp << endl;
    }

    bInitializing = true;

    while(CheckNewKeyFramesOfMap(pMap))
    {
        ProcessNewKeyFrame();
        vpKF.push_back(mpCurrentKeyFrame);
        lpKF.push_back(mpCurrentKeyFrame);
        if(bWindowed)
            vpWindow.push_back(mpCurrentKeyFrame);
    }

    IMU::Bias b(0,0,0,0,0,0);

    // Compute and KF velocities mRwg estimation
    if (!pMap->isImuInitialized())
    {
        Eigen::Matrix3f Rwg;
        Eigen::Vector3f dirG;
        dirG.setZero();
        for(vector<KeyFrame*>::iterator itKF = vpKF.begin(); itKF!=vpKF.end(); itKF++)
        {
            if (!(*itKF)->mpImuPreintegrated)
                continue;
            if (!(*itKF)->mPrevKF)
                continue;

            dirG -= (*itKF)->mPrevKF->GetImuRotation() * (*itKF)->mpImuPreintegrated->GetUpdatedDeltaVelocity();
            Eigen::Vector3f _vel = ((*itKF)->GetImuPosition() - (*itKF)->mPrevKF->GetImuPosition())/(*itKF)->mpImuPreintegrated->dT;
            (*itKF)->SetVelocity(_vel);
            (*itKF)->mPrevKF->SetVelocity(_vel);
        }

        // Project option: with a window, the initial gravity direction comes
        // from the window's keyframes only (velocities above stay set for
        // the whole chain, as the full inertial BA uses them).
        if(bWindowed)
        {
            dirG.setZero();
            for(KeyFrame* pKF : vpWindow)
            {
                if(!pKF->mpImuPreintegrated || !pKF->mPrevKF)
                    continue;
                dirG -= pKF->mPrevKF->GetImuRotation() * pKF->mpImuPreintegrated->GetUpdatedDeltaVelocity();
            }
        }

        dirG = dirG/dirG.norm();
        Eigen::Vector3f gI(0.0f, 0.0f, -1.0f);
        Eigen::Vector3f v = gI.cross(dirG);
        const float nv = v.norm();
        const float cosg = gI.dot(dirG);
        const float ang = acos(cosg);
        Eigen::Vector3f vzg = v*ang/nv;
        Rwg = Sophus::SO3f::exp(vzg).matrix();
        mRwg = Rwg.cast<double>();
        mTinit = mpCurrentKeyFrame->mTimeStamp-mFirstTs;
    }
    else
    {
        mRwg = Eigen::Matrix3d::Identity();
        mbg = mpCurrentKeyFrame->GetGyroBias().cast<double>();
        mba = mpCurrentKeyFrame->GetAccBias().cast<double>();
    }

    mScale=1.0;

    mInitTime = mpTracker->mLastFrame.mTimeStamp-vpInitKF.front()->mTimeStamp;

    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    const int checkMode = bFirstInit ? mpTracker->InitCheckMode() : 0;
    ScaleProfile scaleProfile;

    // The optimization writes its biases into the keyframes and
    // reintegrates them. Keep the previous biases so a rejected attempt can
    // be undone (tracking copies the last keyframe's bias into new frames).
    const bool bGateAttempt = bGate && bFirstInit;
    std::vector<IMU::Bias> previousBiases;
    if(checkMode >= 2 || bGateAttempt)
    {
        for(KeyFrame* pKF : vpKF)
            previousBiases.push_back(pKF->GetImuBias());
    }
    // Project option (IMU.InitGateRefine): after a gated initialization,
    // VIBA 1 and 2 re-estimate scale and gravity with the gate's BA (free
    // poses) on the newest inertial keyframes instead of upstream's
    // inertial-only optimization with fixed poses, which shrank a correct
    // scale by 0.55-0.98 on KITTI 06. As in DM-VIO, the new estimate is only
    // taken if its scale is at least as certain as the accepted one;
    // otherwise scale and gravity are left unchanged. The full inertial BA
    // below runs in both cases.
    //
    // The BA keeps an accelerometer bias prior even where upstream has none
    // (VIBA 2: priorA = 0), at upstream's VIBA 1 value. With free poses,
    // free gravity and a free bias, gravity tilted by about 2 degrees and
    // the bias rose to 0.5 m/s^2 (KITTI 06; ground truth gives ~0.005), and
    // the next ScaleRefinement then shrank the map by 0.16.
    const bool bGateRefine = bGate && !bFirstInit && mpTracker->InitGateRefine();
    if(bGateRefine)
    {
        const float kRefinePriorA = 1e5f;
        const float refinePriorA = priorA > 0.f ? priorA : kRefinePriorA;
        const std::vector<KeyFrame*> vpRefineWindow = RecentKeyFrames(vpInitKF, mpTracker->InitGateWindow());
        if(!ScaleGateAccepts(vpRefineWindow, vpKF, refinePriorA, false, mdAcceptedScaleSigma))
        {
            mScale = 1.0;
            mRwg = Eigen::Matrix3d::Identity();
        }
    }
    else
    {
        Optimizer::InertialOptimization(pMap, mRwg, mScale, mbg, mba, mbMonocular, infoInertial, false, false, priorG, priorA,
                                        bWindowed ? &vpWindow : nullptr,
                                        checkMode > 0 ? &scaleProfile : nullptr);
    }

    if(bWindowed)
    {
        // Keyframes before the window were not in the optimization: give
        // them the estimated biases, as InertialOptimization does for its own.
        const IMU::Bias bias(mba(0), mba(1), mba(2), mbg(0), mbg(1), mbg(2));
        const std::set<KeyFrame*> sWindow(vpWindow.begin(), vpWindow.end());
        for(KeyFrame* pKF : vpKF)
        {
            if(sWindow.count(pKF) || pKF->isBad())
                continue;

            const bool bGyroChanged = (pKF->GetGyroBias() - mbg.cast<float>()).norm() > 0.01;
            pKF->SetNewBias(bias);
            if(bGyroChanged && pKF->mpImuPreintegrated)
                pKF->mpImuPreintegrated->Reintegrate();
        }
    }

    std::chrono::steady_clock::time_point t1 = std::chrono::steady_clock::now();

    cout << "[IMU OPT DBG]"
         << " KFs=" << vpInitKF.size()
         << " span=" << (vpInitKF.back()->mTimeStamp - vpInitKF.front()->mTimeStamp)
         << " initTime=" << mInitTime
         << " scale=" << mScale
         << " bg=[" << mbg.transpose() << "]"
         << " ba=[" << mba.transpose() << "]"
         << " Rwg=["
         << mRwg(0,0) << ',' << mRwg(0,1) << ',' << mRwg(0,2) << ';'
         << mRwg(1,0) << ',' << mRwg(1,1) << ',' << mRwg(1,2) << ';'
         << mRwg(2,0) << ',' << mRwg(2,1) << ',' << mRwg(2,2) << ']'
         << endl;

    // Project option: accept the first initialization only if the window
    // constrains the scale. A rejected attempt returns like the upstream
    // "scale too small" case: the visual map is kept and the next keyframe
    // tries again.
    if(checkMode > 0)
    {
        const float acceleration = GravityFreeAccelerationRms(vpInitKF, mRwg);
        const float minRise = mpTracker->InitMinRelativeScaleRise();
        const float minAcceleration = mpTracker->InitMinAcceleration();

        const bool riseOk = minRise <= 0.f || scaleProfile.RelativeRise() >= minRise;
        const bool accelerationOk = minAcceleration <= 0.f || acceleration >= minAcceleration;
        const bool reject = checkMode >= 2 && !(riseOk && accelerationOk);

        cout << "[IMU INIT CHECK] KFs=" << vpInitKF.size()
             << " scale=" << mScale
             << " chi2=" << scaleProfile.chi2
             << " chi2_half=" << scaleProfile.chi2Half
             << " chi2_double=" << scaleProfile.chi2Double
             << " rise=" << scaleProfile.Rise()
             << " relative_rise=" << scaleProfile.RelativeRise()
             << " acc_rms=" << acceleration
             << (reject ? " -> reject" : " -> accept") << endl;

        if(reject)
        {
            for(size_t i = 0; i < vpKF.size(); ++i)
            {
                KeyFrame* pKF = vpKF[i];
                if(pKF->isBad())
                    continue;

                pKF->SetNewBias(previousBiases[i]);
                if(pKF->mpImuPreintegrated)
                    pKF->mpImuPreintegrated->Reintegrate();
            }

            bInitializing=false;
            return;
        }
    }

    if(bGateAttempt && !ScaleGateAccepts(vpInitKF, vpKF, priorA, mpTracker->InitGateMultiStart(),
                                          mpTracker->InitMaxScaleSigma()))
    {
        for(size_t i = 0; i < vpKF.size(); ++i)
        {
            KeyFrame* pKF = vpKF[i];
            if(pKF->isBad())
                continue;

            pKF->SetNewBias(previousBiases[i]);
            if(pKF->mpImuPreintegrated)
                pKF->mpImuPreintegrated->Reintegrate();
        }

        bInitializing=false;
        return;
    }

    if (mScale<1e-1)
    {
        cout << "scale too small" << endl;
        bInitializing=false;
        return;
    }

    // Project fix: the first estimate of scale and velocities keeps the visual
    // poses fixed. If the camera hardly moved when the map was created, these
    // poses are poor and the estimate is far off (TUM-VI room 1: often 0.1-0.5
    // of the true size). The full inertial BA below repairs both. Upstream lets
    // tracking use the first estimate while the BA runs, which often loses the
    // new map. Here tracking waits (about 0.1-0.5 s, once per map) until the
    // result of the BA has been applied.
    unique_lock<mutex> firstInitLock(pMap->mMutexMapUpdate, std::defer_lock);
    if(bFirstInit && bFIBA)
        firstInitLock.lock();

    // Locks the map update mutex, unless firstInitLock holds it already.
    const auto lockMapUpdate = [&]()
    {
        unique_lock<mutex> lock(pMap->mMutexMapUpdate, std::defer_lock);
        if(!firstInitLock.owns_lock())
            lock.lock();
        return lock;
    };

    // Before this line we are not changing the map
    {
        unique_lock<mutex> lock = lockMapUpdate();
        if ((fabs(mScale - 1.f) > 0.00001) || !mbMonocular) {
            Sophus::SE3f Twg(mRwg.cast<float>().transpose(), Eigen::Vector3f::Zero());
            pMap->ApplyScaledRotation(Twg, mScale, true);
            if (IsTrackingMap(pMap))
                mpTracker->UpdateFrameIMU(mScale, vpKF[0]->GetImuBias(), mpCurrentKeyFrame);
        }

        // Check if initialization OK
        if (!pMap->isImuInitialized())
        {
            const std::vector<KeyFrame*>& vpInertial = bGateAttempt ? vpWindow : vpKF;
            for (size_t i = 0; i < vpInertial.size(); i++) {
                KeyFrame *pKF2 = vpInertial[i];
                pKF2->bImu = true;
            }
        }
    }

    {
        // Project fix: the tracker's frames, last keyframe and IMU start time
        // are updated only while it still tracks pMap (checked under pMap's
        // update mutex, which tracking holds when it starts a new map after
        // losing track). Upstream did this outside the lock, unconditionally.
        unique_lock<mutex> lock = lockMapUpdate();
        const bool bTrackingMap = IsTrackingMap(pMap);

        if (bTrackingMap)
            mpTracker->UpdateFrameIMU(1.0,vpKF[0]->GetImuBias(),mpCurrentKeyFrame);

        if (!pMap->isImuInitialized())
        {
            pMap->SetImuInitialized();
            if (bTrackingMap)
                mpTracker->t0IMU = mpTracker->mCurrentFrame.mTimeStamp;
            mpCurrentKeyFrame->bImu = true;
        }
    }

    std::chrono::steady_clock::time_point t4 = std::chrono::steady_clock::now();
    if (bFIBA)
    {
        if (priorA!=0.f)
            Optimizer::FullInertialBA(pMap, 100, false, mpCurrentKeyFrame->mnId, NULL, true, priorG, priorA);
        else
            Optimizer::FullInertialBA(pMap, 100, false, mpCurrentKeyFrame->mnId, NULL, false);
    }

    std::chrono::steady_clock::time_point t5 = std::chrono::steady_clock::now();

    // Project diagnostic: metric speed of the newest keyframe after the
    // inertial-only estimate and after the full inertial BA (its result is
    // applied below), to check the scale against ground truth.
    cout << "[IMU INIT SPEED] KF=" << mpCurrentKeyFrame->mnId
         << " t=" << mpCurrentKeyFrame->mTimeStamp
         << " speed=" << mpCurrentKeyFrame->GetVelocity().norm()
         << " speed_after_BA=" << (bFIBA ? mpCurrentKeyFrame->mVwbGBA.norm() : -1.f) << endl;

    Verbose::PrintMess("Global Bundle Adjustment finished\nUpdating map ...", Verbose::VERBOSITY_NORMAL);

    // Get Map Mutex
    unique_lock<mutex> lock = lockMapUpdate();

    unsigned long GBAid = mpCurrentKeyFrame->mnId;

    // Process keyframes in the queue
    while(CheckNewKeyFramesOfMap(pMap))
    {
        ProcessNewKeyFrame();
        vpKF.push_back(mpCurrentKeyFrame);
        lpKF.push_back(mpCurrentKeyFrame);
    }

    // Project fix: keyframes and points created while the BA was running are
    // still in the map scale from before it. Upstream moves them rigidly with
    // their parent, so their distances and speeds keep the old scale and
    // tracking is lost when the BA changes the scale much.
    const float baScale = mbMonocular ? ScaleChangeOfBA(vpKF, GBAid) : 1.f;

    // Correct keyframes starting at map first keyframe
    list<KeyFrame*> lpKFtoCheck(pMap->mvpKeyFrameOrigins.begin(),pMap->mvpKeyFrameOrigins.end());

    while(!lpKFtoCheck.empty())
    {
        KeyFrame* pKF = lpKFtoCheck.front();
        const set<KeyFrame*> sChilds = pKF->GetChilds();
        Sophus::SE3f Twc = pKF->GetPoseInverse();
        for(set<KeyFrame*>::const_iterator sit=sChilds.begin();sit!=sChilds.end();sit++)
        {
            KeyFrame* pChild = *sit;
            if(!pChild || pChild->isBad())
                continue;

            if(pChild->mnBAGlobalForKF!=GBAid)
            {
                Sophus::SE3f Tchildc = pChild->GetPose() * Twc;
                Tchildc.translation() *= baScale;
                pChild->mTcwGBA = Tchildc * pKF->mTcwGBA;

                Sophus::SO3f Rcor = pChild->mTcwGBA.so3().inverse() * pChild->GetPose().so3();
                if(pChild->isVelocitySet()){
                    pChild->mVwbGBA = baScale * (Rcor * pChild->GetVelocity());
                }
                else {
                    Verbose::PrintMess("Child velocity empty!! ", Verbose::VERBOSITY_NORMAL);
                }

                pChild->mBiasGBA = pChild->GetImuBias();
                pChild->mnBAGlobalForKF = GBAid;

            }
            lpKFtoCheck.push_back(pChild);
        }

        pKF->mTcwBefGBA = pKF->GetPose();
        pKF->SetPose(pKF->mTcwGBA);

        if(pKF->bImu)
        {
            pKF->mVwbBefGBA = pKF->GetVelocity();
            pKF->SetVelocity(pKF->mVwbGBA);
            pKF->SetNewBias(pKF->mBiasGBA);
        } else {
            cout << "KF " << pKF->mnId << " not set to inertial!! \n";
        }

        lpKFtoCheck.pop_front();
    }

    // Correct MapPoints
    const vector<MapPoint*> vpMPs = pMap->GetAllMapPoints();

    for(size_t i=0; i<vpMPs.size(); i++)
    {
        MapPoint* pMP = vpMPs[i];

        if(pMP->isBad())
            continue;

        if(pMP->mnBAGlobalForKF==GBAid)
        {
            // If optimized by Global BA, just update
            pMP->SetWorldPos(pMP->mPosGBA);
        }
        else
        {
            // Update according to the correction of its reference keyframe
            KeyFrame* pRefKF = pMP->GetReferenceKeyFrame();

            if(pRefKF->mnBAGlobalForKF!=GBAid)
                continue;

            // Map to non-corrected camera
            Eigen::Vector3f Xc = pRefKF->mTcwBefGBA * pMP->GetWorldPos();

            // Backproject using corrected camera
            pMP->SetWorldPos(pRefKF->GetPoseInverse() * (baScale * Xc));
        }

        // Project fix: the BA may change the map scale. Refresh the range of
        // viewing distances of the point as well; with the range of the old
        // scale, tracking finds no map point in the next frame.
        pMP->UpdateNormalAndDepth();
    }

    // The tracker's frames are stored relative to their keyframes.
    if(mbMonocular && IsTrackingMap(pMap))
        mpTracker->UpdateFrameIMU(baScale, mpCurrentKeyFrame->GetImuBias(), mpCurrentKeyFrame);

    Verbose::PrintMess("Map updated!", Verbose::VERBOSITY_NORMAL);

    mnKFs=vpKF.size();
    mIdxInit++;

    {
        // Project fix: discard only queued keyframes of pMap (upstream
        // behaviour). Keyframes of a map that tracking started meanwhile stay
        // queued: tracking references them, and the map needs them.
        unique_lock<mutex> lockNewKFs(mMutexNewKFs);
        list<KeyFrame*>::iterator lit = mlNewKeyFrames.begin();
        while(lit != mlNewKeyFrames.end())
        {
            if((*lit)->GetMap() != pMap)
            {
                ++lit;
                continue;
            }

            (*lit)->SetBadFlag();
            delete *lit;
            lit = mlNewKeyFrames.erase(lit);
        }
    }

    // Project fix: upstream set the tracking state to OK unconditionally.
    // If tracking has started a new map meanwhile, that overwrote the new
    // map's NO_IMAGES_YET state, and the next frame ran the OK branch with a
    // null reference keyframe (crash in TrackReferenceKeyFrame).
    if (IsTrackingMap(pMap))
        mpTracker->mState=Tracking::OK;
    else
        cout << "[IMU INIT] map " << pMap->GetId() << " is no longer the tracking map;"
             << " tracking state left unchanged" << endl;
    bInitializing = false;

    pMap->IncreaseChangeIndex();

    return;
}

void LocalMapping::ScaleRefinement()
{
    // Minimum number of keyframes to compute a solution
    // Minimum time (seconds) between first and last keyframe to compute a solution. Make the difference between monocular and stereo
    // unique_lock<mutex> lock0(mMutexImuInit);
    if (mbResetRequested)
        return;

    DiscardWindowedBA();

    // Retrieve all keyframes in temporal order
    list<KeyFrame*> lpKF;
    KeyFrame* pKF = mpCurrentKeyFrame;
    while(pKF->mPrevKF)
    {
        lpKF.push_front(pKF);
        pKF = pKF->mPrevKF;
    }
    lpKF.push_front(pKF);
    vector<KeyFrame*> vpKF(lpKF.begin(),lpKF.end());

    while(CheckNewKeyFrames())
    {
        ProcessNewKeyFrame();
        vpKF.push_back(mpCurrentKeyFrame);
        lpKF.push_back(mpCurrentKeyFrame);
    }

    const int N = vpKF.size();

    mRwg = Eigen::Matrix3d::Identity();
    mScale=1.0;

    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    Optimizer::InertialOptimization(mpAtlas->GetCurrentMap(), mRwg, mScale);
    std::chrono::steady_clock::time_point t1 = std::chrono::steady_clock::now();

    cout << "[IMU SCALE REFINEMENT] t=" << mpCurrentKeyFrame->mTimeStamp
         << " KFs=" << N << " scale=" << mScale << endl;

    if (mScale<1e-1) // 1e-1
    {
        cout << "scale too small" << endl;
        bInitializing=false;
        return;
    }
    
    Sophus::SO3d so3wg(mRwg);
    // Before this line we are not changing the map
    unique_lock<mutex> lock(mpAtlas->GetCurrentMap()->mMutexMapUpdate);
    std::chrono::steady_clock::time_point t2 = std::chrono::steady_clock::now();
    if ((fabs(mScale-1.f)>0.002)||!mbMonocular)
    {
        Sophus::SE3f Tgw(mRwg.cast<float>().transpose(),Eigen::Vector3f::Zero());
        mpAtlas->GetCurrentMap()->ApplyScaledRotation(Tgw,mScale,true);
        mpTracker->UpdateFrameIMU(mScale,mpCurrentKeyFrame->GetImuBias(),mpCurrentKeyFrame);
    }
    std::chrono::steady_clock::time_point t3 = std::chrono::steady_clock::now();

    for(list<KeyFrame*>::iterator lit = mlNewKeyFrames.begin(), lend=mlNewKeyFrames.end(); lit!=lend; lit++)
    {
        (*lit)->SetBadFlag();
        delete *lit;
    }
    mlNewKeyFrames.clear();

    double t_inertial_only = std::chrono::duration_cast<std::chrono::duration<double> >(t1 - t0).count();

    // To perform pose-inertial opt w.r.t. last keyframe
    mpCurrentKeyFrame->GetMap()->IncreaseChangeIndex();

    return;
}

bool LocalMapping::RefinementInterrupted(Map* pMap)
{
    {
        unique_lock<mutex> lockReset(mMutexReset);
        if(mbResetRequested || mbResetRequestedActiveMap)
            return true;
    }

    return stopRequested() || !IsTrackingMap(pMap);
}

void LocalMapping::LifetimeRefinement()
{
    const int mode = mpTracker->LifetimeRefinementMode();
    if(mode == Tracking::LIFETIME_REFINEMENT_OFF || mTinit < mfNextLifetimeRefinement)
        return;

    Map* pMap = mpCurrentKeyFrame->GetMap();
    if(!pMap->isImuInitialized() || !pMap->GetIniertialBA2())
        return;
    if(!IsTrackingMap(pMap) || mpTracker->mState != Tracking::OK)
        return;

    DiscardWindowedBA();

    const bool bJoint = mode == Tracking::LIFETIME_REFINEMENT_JOINT;
    const vector<KeyFrame*> vpKFs = pMap->GetAllKeyFrames();

    // The joint optimization writes velocities and biases into the keyframes.
    // Keep the previous values so that a discarded estimate can be undone.
    struct InertialState
    {
        Eigen::Vector3f velocity;
        IMU::Bias bias;
    };
    vector<InertialState> vPreviousStates;
    if(bJoint)
    {
        vPreviousStates.reserve(vpKFs.size());
        for(KeyFrame* pKF : vpKFs)
            vPreviousStates.push_back({pKF->GetVelocity(), pKF->GetImuBias()});
    }

    Eigen::Matrix3d Rwg = Eigen::Matrix3d::Identity();
    double scale = 1.0;
    Eigen::Vector3d bg = mpCurrentKeyFrame->GetGyroBias().cast<double>();
    Eigen::Vector3d ba = mpCurrentKeyFrame->GetAccBias().cast<double>();

    const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    if(bJoint)
    {
        // Same estimate as the inertial-only step of VIBA 2 (no bias priors).
        Eigen::MatrixXd covInertial = Eigen::MatrixXd::Zero(9,9);
        Optimizer::InertialOptimization(pMap, Rwg, scale, bg, ba, mbMonocular, covInertial, false, false, 0.f, 0.f);
    }
    else
    {
        // Same estimate as the upstream ScaleRefinement.
        Optimizer::InertialOptimization(pMap, Rwg, scale);
    }
    const std::chrono::steady_clock::time_point t1 = std::chrono::steady_clock::now();
    const double optimizationMs = std::chrono::duration<double,std::milli>(t1 - t0).count();

    // Tracking holds this mutex while it processes a frame, so it can neither
    // use the map nor insert keyframes until the correction is complete.
    unique_lock<mutex> lock(pMap->mMutexMapUpdate);

    const bool bInterrupted = RefinementInterrupted(pMap);
    const bool bValid = std::isfinite(scale) && scale >= 0.1;
    const bool bDiscard = bInterrupted || !bValid;

    cout << "[IMU LIFETIME] mode=" << mode
         << " t=" << mpCurrentKeyFrame->mTimeStamp
         << " mTinit=" << mTinit
         << " KFs=" << vpKFs.size()
         << " scale=" << scale
         << " gravity_deg=" << Eigen::AngleAxisd(Rwg).angle() * 180.0 / M_PI
         << " bg=[" << bg.transpose() << "]"
         << " ba=[" << ba.transpose() << "]"
         << " ms=" << optimizationMs
         << (bInterrupted ? " -> interrupted" : (bValid ? " -> apply" : " -> invalid")) << endl;

    // An interrupted refinement is tried again at the next keyframe.
    if(!bInterrupted)
        mfNextLifetimeRefinement = mTinit + mpTracker->LifetimeRefinementInterval();

    if(bDiscard)
    {
        for(size_t i = 0; i < vPreviousStates.size(); ++i)
        {
            KeyFrame* pKF = vpKFs[i];
            if(pKF->isBad())
                continue;

            pKF->SetVelocity(vPreviousStates[i].velocity);
            pKF->SetNewBias(vPreviousStates[i].bias);
            if(pKF->mpImuPreintegrated)
                pKF->mpImuPreintegrated->Reintegrate();
        }
        return;
    }

    // Insert the keyframes queued meanwhile, so that they are corrected with
    // the map (upstream's ScaleRefinement deletes them instead).
    const IMU::Bias bias(ba(0), ba(1), ba(2), bg(0), bg(1), bg(2));
    while(CheckNewKeyFramesOfMap(pMap))
    {
        ProcessNewKeyFrame();
        if(bJoint)
        {
            mpCurrentKeyFrame->SetNewBias(bias);
            if(mpCurrentKeyFrame->mpImuPreintegrated)
                mpCurrentKeyFrame->mpImuPreintegrated->Reintegrate();
        }
    }

    // As in upstream, a scale change below 0.2 % is not applied. The joint
    // mode always is, because its velocities and biases have changed.
    if(bJoint || fabs(scale - 1.0) > 0.002)
    {
        const Sophus::SE3f Tgw(Rwg.cast<float>().transpose(), Eigen::Vector3f::Zero());
        pMap->ApplyScaledRotation(Tgw, scale, true);
        mpTracker->UpdateFrameIMU(scale, mpCurrentKeyFrame->GetImuBias(), mpCurrentKeyFrame);
    }

    pMap->IncreaseChangeIndex();
}

bool LocalMapping::IsInitializing()
{
    return bInitializing;
}


double LocalMapping::GetCurrKFTime()
{

    if (mpCurrentKeyFrame)
    {
        return mpCurrentKeyFrame->mTimeStamp;
    }
    else
        return 0.0;
}

KeyFrame* LocalMapping::GetCurrKF()
{
    return mpCurrentKeyFrame;
}

} //namespace ORB_SLAM
