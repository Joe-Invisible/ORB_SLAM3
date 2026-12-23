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

#include "FrameDrawer.h"
#include "Tracking.h"
#include "project/filtering/SemanticColors.h"
#include "project/analysis/ReprojectionLogger.h"

#include <opencv2/core/core.hpp>
#include <opencv2/highgui/highgui.hpp>

#include<mutex>

#include <iomanip>
#include <fstream>

namespace ORB_SLAM3
{

namespace
{

cv::Scalar FeatureSemanticColor(project_filtering::PointClassification classification)
{
    const auto color = project_filtering::ColorForPoint(classification);
    return cv::Scalar(color.blue, color.green, color.red);
}

} // namespace

FrameDrawer::FrameDrawer(Atlas* pAtlas, bool logFeaturePoints):
    both(false),mpAtlas(pAtlas),mbLogFeaturePoints(logFeaturePoints)
{
    mState=Tracking::SYSTEM_NOT_READY;
    mIm = cv::Mat(480,640,CV_8UC3, cv::Scalar(0,0,0));
    mImRight = cv::Mat(480,640,CV_8UC3, cv::Scalar(0,0,0));
}

cv::Mat FrameDrawer::DrawFrame(float imageScale)
{
    cv::Mat im;
    vector<cv::KeyPoint> vIniKeys; // Initialization: KeyPoints in reference frame
    vector<int> vMatches; // Initialization: correspondeces with reference keypoints
    vector<cv::KeyPoint> vCurrentKeys; // KeyPoints in current frame
    vector<bool> vbVO, vbMap; // Tracked MapPoints in current frame
    bool semanticColors;
    std::vector<project_filtering::PointClassification> featureSemantics;
    vector<pair<cv::Point2f, cv::Point2f> > vTracks;
    int state; // Tracking state
    vector<float> vCurrentDepth;
    float thDepth;
    double elapsedTime;

    Frame currentFrame;
    vector<MapPoint*> vpLocalMap;
    vector<cv::KeyPoint> vMatchesKeys;
    vector<MapPoint*> vpMatchedMPs;
    vector<cv::KeyPoint> vOutlierKeys;
    vector<MapPoint*> vpOutlierMPs;
    map<long unsigned int, cv::Point2f> mProjectPoints;
    map<long unsigned int, cv::Point2f> mMatchedInImage;

    cv::Scalar standardColor(0,255,0);
    cv::Scalar odometryColor(255,0,0);

    //Copy variables within scoped mutex
    {
        unique_lock<mutex> lock(mMutex);
        elapsedTime = mElapsedTime;
        state=mState;
        if(mState==Tracking::SYSTEM_NOT_READY)
            mState=Tracking::NO_IMAGES_YET;

        mIm.copyTo(im);
        semanticColors = mbSemanticColors;
        if (semanticColors)
        {
            vCurrentKeys = mvCurrentKeys;
            featureSemantics = mvFeatureSemantics;
        }

        if(mState==Tracking::NOT_INITIALIZED)
        {
            vCurrentKeys = mvCurrentKeys;
            vIniKeys = mvIniKeys;
            vMatches = mvIniMatches;
            vTracks = mvTracks;
        }
        else if(mState==Tracking::OK)
        {
            vCurrentKeys = mvCurrentKeys;
            vbVO = mvbVO;
            vbMap = mvbMap;

            currentFrame = mCurrentFrame;
            vpLocalMap = mvpLocalMap;
            vMatchesKeys = mvMatchedKeys;
            vpMatchedMPs = mvpMatchedMPs;
            vOutlierKeys = mvOutlierKeys;
            vpOutlierMPs = mvpOutlierMPs;
            mProjectPoints = mmProjectPoints;
            mMatchedInImage = mmMatchedInImage;

            vCurrentDepth = mvCurrentDepth;
            thDepth = mThDepth;

        }
        else if(mState==Tracking::LOST)
        {
            vCurrentKeys = mvCurrentKeys;
        }
    }

    if(imageScale != 1.f)
    {
        int imWidth = im.cols / imageScale;
        int imHeight = im.rows / imageScale;
        cv::resize(im, im, cv::Size(imWidth, imHeight));
    }

    if(im.channels()<3) //this should be always true
        cvtColor(im,im,cv::COLOR_GRAY2BGR);

    // Draw extracted features at their own image coordinates. Unassociated
    // features have no point belief, and a delayed mask belongs to its keyframe.
    if (semanticColors && state != Tracking::OK)
    {
        for (const auto& key : vCurrentKeys)
            cv::circle(im, key.pt / imageScale, 1, cv::Scalar(160, 160, 160), -1);
    }

    //Draw
    if(state==Tracking::NOT_INITIALIZED)
    {
        for(unsigned int i=0; i<vMatches.size(); i++)
        {
            if(vMatches[i]>=0)
            {
                cv::Point2f pt1,pt2;
                if(imageScale != 1.f)
                {
                    pt1 = vIniKeys[i].pt / imageScale;
                    pt2 = vCurrentKeys[vMatches[i]].pt / imageScale;
                }
                else
                {
                    pt1 = vIniKeys[i].pt;
                    pt2 = vCurrentKeys[vMatches[i]].pt;
                }
                cv::line(im,pt1,pt2,standardColor);
            }
        }
        for(vector<pair<cv::Point2f, cv::Point2f> >::iterator it=vTracks.begin(); it!=vTracks.end(); it++)
        {
            cv::Point2f pt1,pt2;
            if(imageScale != 1.f)
            {
                pt1 = (*it).first / imageScale;
                pt2 = (*it).second / imageScale;
            }
            else
            {
                pt1 = (*it).first;
                pt2 = (*it).second;
            }
            cv::line(im,pt1,pt2, standardColor,5);
        }

    }
    else if(state==Tracking::OK) //TRACKING
    {
        mnTracked=0;
        mnTrackedVO=0;
        const float r = 5;
        int n = vCurrentKeys.size();

        // DEBUG: show every extracted ORB keypoint in gray
        for(const auto &kp : vCurrentKeys)
        {
            cv::Point2f p = kp.pt;

            if(imageScale != 1.f)
                p /= imageScale;

            cv::circle(im, p, 1, cv::Scalar(160,160,160), -1);
        }

        for(int i=0;i<n;i++)
        {
            if(vbVO[i] || vbMap[i])
            {
                cv::Point2f pt1,pt2;
                cv::Point2f point;
                if(imageScale != 1.f)
                {
                    point = vCurrentKeys[i].pt / imageScale;
                    float px = vCurrentKeys[i].pt.x / imageScale;
                    float py = vCurrentKeys[i].pt.y / imageScale;
                    pt1.x=px-r;
                    pt1.y=py-r;
                    pt2.x=px+r;
                    pt2.y=py+r;
                }
                else
                {
                    point = vCurrentKeys[i].pt;
                    pt1.x=vCurrentKeys[i].pt.x-r;
                    pt1.y=vCurrentKeys[i].pt.y-r;
                    pt2.x=vCurrentKeys[i].pt.x+r;
                    pt2.y=vCurrentKeys[i].pt.y+r;
                }

                // This is a match to a MapPoint in the map
                if(vbMap[i])
                {
                    const cv::Scalar color = semanticColors
                        ? FeatureSemanticColor(featureSemantics[i]) : standardColor;
                    cv::rectangle(im, pt1, pt2, color);
                    cv::circle(im, point, 2, color, -1);
                    mnTracked++;
                }
                else // This is match to a "visual odometry" MapPoint created in the last frame
                {
                    const cv::Scalar color = semanticColors ? cv::Scalar::all(160) : odometryColor;
                    cv::rectangle(im, pt1, pt2, color);
                    cv::circle(im, point, 2, color, -1);
                    mnTrackedVO++;
                }
            }
        }

        // Mark geometric outliers separately from semantic classifications.
        for(const auto &kp : vOutlierKeys)
        {
            cv::Point2f p = kp.pt;

            if(imageScale != 1.f)
                p /= imageScale;

            cv::drawMarker(
                im,
                p,
                semanticColors ? cv::Scalar(0,165,255) : cv::Scalar(0,0,255),
                cv::MARKER_TILTED_CROSS,
                8,
                1
            );
        }

        // DEBUG: counts
        stringstream dbg;
        dbg << "ORB: " << n
            << "  map inliers: " << mnTracked
            << "  VO: " << mnTrackedVO
            << "  outliers: " << vOutlierKeys.size();

        cv::putText(
            im,
            dbg.str(),
            cv::Point(10,20),
            cv::FONT_HERSHEY_PLAIN,
            1.0,
            cv::Scalar(255,255,255),
            1
        );
    }

    if (semanticColors)
    {
        using project_filtering::PointClassification;
        int x = 8;
        const int y = im.rows - 9;
        const auto entry = [&](const char* label, const cv::Scalar& color) {
            const int width = cv::getTextSize(label, cv::FONT_HERSHEY_PLAIN, 1, 1, nullptr).width;
            cv::rectangle(im, cv::Point(x - 3, y - 13), cv::Point(x + width + 4, y + 4),
                          cv::Scalar::all(20), -1);
            cv::putText(im, label, {x, y}, cv::FONT_HERSHEY_PLAIN, 1, color, 1, cv::LINE_AA);
            x += width + 12;
        };
        entry("Static", FeatureSemanticColor(PointClassification::Static));
        entry("Unknown map point", FeatureSemanticColor(PointClassification::Unknown));
        entry("Dynamic", FeatureSemanticColor(PointClassification::Dynamic));
        entry("No map point", cv::Scalar::all(160));
        entry("Geometric outlier", cv::Scalar(0, 165, 255));
    }

    cv::Mat imWithInfo;
    DrawTextInfo(im, state, elapsedTime, imWithInfo);

    return imWithInfo;
}

cv::Mat FrameDrawer::DrawRightFrame(float imageScale)
{
    cv::Mat im;
    vector<cv::KeyPoint> vIniKeys; // Initialization: KeyPoints in reference frame
    vector<int> vMatches; // Initialization: correspondeces with reference keypoints
    vector<cv::KeyPoint> vCurrentKeys; // KeyPoints in current frame
    vector<bool> vbVO, vbMap; // Tracked MapPoints in current frame
    int state; // Tracking state
    double elapsedTime;

    //Copy variables within scoped mutex
    {
        unique_lock<mutex> lock(mMutex);
        elapsedTime = mElapsedTime;
        state=mState;
        if(mState==Tracking::SYSTEM_NOT_READY)
            mState=Tracking::NO_IMAGES_YET;

        mImRight.copyTo(im);

        if(mState==Tracking::NOT_INITIALIZED)
        {
            vCurrentKeys = mvCurrentKeysRight;
            vIniKeys = mvIniKeys;
            vMatches = mvIniMatches;
        }
        else if(mState==Tracking::OK)
        {
            vCurrentKeys = mvCurrentKeysRight;
            vbVO = mvbVO;
            vbMap = mvbMap;
        }
        else if(mState==Tracking::LOST)
        {
            vCurrentKeys = mvCurrentKeysRight;
        }
    } // destroy scoped mutex -> release mutex

    if(imageScale != 1.f)
    {
        int imWidth = im.cols / imageScale;
        int imHeight = im.rows / imageScale;
        cv::resize(im, im, cv::Size(imWidth, imHeight));
    }

    if(im.channels()<3) //this should be always true
        cvtColor(im,im,cv::COLOR_GRAY2BGR);

    //Draw
    if(state==Tracking::NOT_INITIALIZED) //INITIALIZING
    {
        for(unsigned int i=0; i<vMatches.size(); i++)
        {
            if(vMatches[i]>=0)
            {
                cv::Point2f pt1,pt2;
                if(imageScale != 1.f)
                {
                    pt1 = vIniKeys[i].pt / imageScale;
                    pt2 = vCurrentKeys[vMatches[i]].pt / imageScale;
                }
                else
                {
                    pt1 = vIniKeys[i].pt;
                    pt2 = vCurrentKeys[vMatches[i]].pt;
                }

                cv::line(im,pt1,pt2,cv::Scalar(0,255,0));
            }
        }
    }
    else if(state==Tracking::OK) //TRACKING
    {
        mnTracked=0;
        mnTrackedVO=0;
        const float r = 5;
        const int n = mvCurrentKeysRight.size();
        const int Nleft = mvCurrentKeys.size();

        for(int i=0;i<n;i++)
        {
            if(vbVO[i + Nleft] || vbMap[i + Nleft])
            {
                cv::Point2f pt1,pt2;
                cv::Point2f point;
                if(imageScale != 1.f)
                {
                    point = mvCurrentKeysRight[i].pt / imageScale;
                    float px = mvCurrentKeysRight[i].pt.x / imageScale;
                    float py = mvCurrentKeysRight[i].pt.y / imageScale;
                    pt1.x=px-r;
                    pt1.y=py-r;
                    pt2.x=px+r;
                    pt2.y=py+r;
                }
                else
                {
                    point = mvCurrentKeysRight[i].pt;
                    pt1.x=mvCurrentKeysRight[i].pt.x-r;
                    pt1.y=mvCurrentKeysRight[i].pt.y-r;
                    pt2.x=mvCurrentKeysRight[i].pt.x+r;
                    pt2.y=mvCurrentKeysRight[i].pt.y+r;
                }

                // This is a match to a MapPoint in the map
                if(vbMap[i + Nleft])
                {
                    cv::rectangle(im,pt1,pt2,cv::Scalar(0,255,0));
                    cv::circle(im,point,2,cv::Scalar(0,255,0),-1);
                    mnTracked++;
                }
                else // This is match to a "visual odometry" MapPoint created in the last frame
                {
                    cv::rectangle(im,pt1,pt2,cv::Scalar(255,0,0));
                    cv::circle(im,point,2,cv::Scalar(255,0,0),-1);
                    mnTrackedVO++;
                }
            }
        }
    }

    cv::Mat imWithInfo;
    DrawTextInfo(im, state, elapsedTime, imWithInfo);

    return imWithInfo;
}



void FrameDrawer::DrawTextInfo(cv::Mat &im, int nState, double elapsedTime, cv::Mat &imText)
{
    stringstream s;
    if(nState==Tracking::NO_IMAGES_YET)
        s << " WAITING FOR IMAGES";
    else if(nState==Tracking::NOT_INITIALIZED)
        s << " TRYING TO INITIALIZE ";
    else if(nState==Tracking::OK)
    {
        if(!mbOnlyTracking)
            s << "SLAM MODE |  ";
        else
            s << "LOCALIZATION | ";
        int nMaps = mpAtlas->CountMaps();
        int nKFs = mpAtlas->KeyFramesInMap();
        int nMPs = mpAtlas->MapPointsInMap();
        s << "Maps: " << nMaps << ", KFs: " << nKFs << ", MPs: " << nMPs << ", Matches: " << mnTracked;
        if(mnTrackedVO>0)
            s << ", + VO matches: " << mnTrackedVO;
    }
    else if(nState==Tracking::LOST)
    {
        s << " TRACK LOST. TRYING TO RELOCALIZE ";
    }
    else if(nState==Tracking::SYSTEM_NOT_READY)
    {
        s << " LOADING ORB VOCABULARY. PLEASE WAIT...";
    }

    s << " | t: " << fixed << setprecision(2)
        << elapsedTime << " s";

    int baseline=0;
    cv::Size textSize = cv::getTextSize(s.str(),cv::FONT_HERSHEY_PLAIN,1,1,&baseline);

    imText = cv::Mat(im.rows+textSize.height+10,im.cols,im.type());
    im.copyTo(imText.rowRange(0,im.rows).colRange(0,im.cols));
    imText.rowRange(im.rows,imText.rows) = cv::Mat::zeros(textSize.height+10,im.cols,im.type());
    cv::putText(imText,s.str(),cv::Point(5,imText.rows-5),cv::FONT_HERSHEY_PLAIN,1,cv::Scalar(255,255,255),1,8);

}

unsigned long FrameDrawer::UpdateCount()
{
    unique_lock<mutex> lock(mMutex);
    return mnUpdates;
}

void FrameDrawer::Update(Tracking *pTracker)
{
    unique_lock<mutex> lock(mMutex);
    ++mnUpdates;
    auto* currentMap = mpAtlas->GetCurrentMap();
    project_analysis::LogTrackingReprojection(pTracker->mCurrentFrame, pTracker->mState,
                                              currentMap ? static_cast<long>(currentMap->GetId()) : -1);
    pTracker->mImGray.copyTo(mIm);
    mvCurrentKeys=pTracker->mCurrentFrame.mvKeys;
    mThDepth = pTracker->mCurrentFrame.mThDepth;
    mvCurrentDepth = pTracker->mCurrentFrame.mvDepth;

    if(both){
        mvCurrentKeysRight = pTracker->mCurrentFrame.mvKeysRight;
        pTracker->mImRight.copyTo(mImRight);
        N = mvCurrentKeys.size() + mvCurrentKeysRight.size();
    }
    else{
        N = mvCurrentKeys.size();
    }

    // Per-frame summary log.
    static std::ofstream featureLog("feature_counts.csv");
    static bool headerWritten = false;

    // Keep the log time relative to the first frame seen by FrameDrawer.
    static double firstTimestamp = -1.0;

    if(!headerWritten)
    {
        featureLog << "time,total_orb,map_inliers,vo_inliers,outliers\n";
        headerWritten = true;
    }

    const double timestamp = pTracker->mCurrentFrame.mTimeStamp;

    if(firstTimestamp < 0.0)
        firstTimestamp = timestamp;

    const double elapsedTime = timestamp - firstTimestamp;

    mvbVO = vector<bool>(N,false);
    mvbMap = vector<bool>(N,false);
    mbSemanticColors = pTracker->AsyncSemanticsEnabled();
    mvFeatureSemantics.clear();
    if (mbSemanticColors)
        mvFeatureSemantics.resize(N, project_filtering::PointClassification::Unknown);
    mbOnlyTracking = pTracker->mbOnlyTracking;

    // Variables for the visualization.
    mCurrentFrame = pTracker->mCurrentFrame;
    if(!mbHaveFirstTimestamp)
    {
        mFirstTimestamp = pTracker->mCurrentFrame.mTimeStamp;
        mbHaveFirstTimestamp = true;
    }

    mElapsedTime = pTracker->mCurrentFrame.mTimeStamp - mFirstTimestamp;
    mmProjectPoints = mCurrentFrame.mmProjectPoints;
    mmMatchedInImage.clear();

    mvpLocalMap = pTracker->GetLocalMapMPS();
    mvMatchedKeys.clear();
    mvMatchedKeys.reserve(N);
    mvpMatchedMPs.clear();
    mvpMatchedMPs.reserve(N);
    mvOutlierKeys.clear();
    mvOutlierKeys.reserve(N);
    mvpOutlierMPs.clear();
    mvpOutlierMPs.reserve(N);

    int nMapInliers = 0;
    int nVOInliers = 0;
    int nOutliers = 0;

    if(pTracker->mLastProcessedState==Tracking::NOT_INITIALIZED)
    {
        mvIniKeys=pTracker->mInitialFrame.mvKeys;
        mvIniMatches=pTracker->mvIniMatches;
    }
    else if(pTracker->mLastProcessedState==Tracking::OK)
    {
        for(int i=0;i<N;i++)
        {
            MapPoint* pMP = pTracker->mCurrentFrame.mvpMapPoints[i];
            if(pMP)
            {
                if(!pTracker->mCurrentFrame.mvbOutlier[i])
                {
                    if(pMP->Observations()>0)
                    {
                        mvbMap[i]=true;
                        if (mbSemanticColors)
                            mvFeatureSemantics[i] = pMP->SemanticClassification();
                        nMapInliers++;
                    }
                    else
                    {
                        mvbVO[i]=true;
                        nVOInliers++;
                    }
                    mmMatchedInImage[pMP->mnId] = mvCurrentKeys[i].pt;
                }
                else
                {
                    mvpOutlierMPs.push_back(pMP);
                    mvOutlierKeys.push_back(mvCurrentKeys[i]);
                    nOutliers++;
                }
            }
        }
    }

    // One summary row per processed frame.
    featureLog << std::fixed << std::setprecision(6)
               << elapsedTime << ","
               << N << ","
               << nMapInliers << ","
               << nVOInliers << ","
               << nOutliers << "\n";
    featureLog.flush();

    if(mbLogFeaturePoints)
        LogFeaturePoints(pTracker, elapsedTime);

    mState=static_cast<int>(pTracker->mLastProcessedState);
}

void FrameDrawer::LogFeaturePoints(Tracking *pTracker, double elapsedTime)
{
    // For RGB-D, this logs all keypoints in mvCurrentKeys.
    static std::ofstream featurePointLog("feature_points.csv");
    static bool pointHeaderWritten = false;

    if(!pointHeaderWritten)
    {
        featurePointLog
            << "time,timestamp,feature_id,x,y,status,map_point_id,observations\n";
        pointHeaderWritten = true;
    }

    const double timestamp = pTracker->mCurrentFrame.mTimeStamp;

    // One row per ORB feature in the main/left image.
    // status is one of:
    //   orb_only    : extracted ORB feature with no accepted MapPoint association
    //   map_inlier  : accepted association to an established MapPoint
    //   vo_inlier   : accepted association to a temporary VO MapPoint
    //   outlier     : MapPoint association rejected by tracking
    const int nLeft = static_cast<int>(mvCurrentKeys.size());

    for(int i=0; i<nLeft; i++)
    {
        const cv::KeyPoint &kp = mvCurrentKeys[i];
        MapPoint* pMP = nullptr;

        if(i < static_cast<int>(pTracker->mCurrentFrame.mvpMapPoints.size()))
            pMP = pTracker->mCurrentFrame.mvpMapPoints[i];

        string status = "orb_only";
        int observations = 0;

        if(pMP)
        {
            observations = pMP->Observations();

            if(pTracker->mLastProcessedState==Tracking::OK)
            {
                const bool isOutlier =
                    i < static_cast<int>(pTracker->mCurrentFrame.mvbOutlier.size()) &&
                    pTracker->mCurrentFrame.mvbOutlier[i];

                if(isOutlier)
                    status = "outlier";
                else if(observations > 0)
                    status = "map_inlier";
                else
                    status = "vo_inlier";
            }
        }

        featurePointLog << std::fixed << std::setprecision(6)
                        << elapsedTime << ","
                        << timestamp << ","
                        << i << ","
                        << kp.pt.x << ","
                        << kp.pt.y << ","
                        << status << ",";

        if(pMP)
            featurePointLog << pMP->mnId;
        else
            featurePointLog << -1;

        featurePointLog << "," << observations << "\n";
    }
}

} //namespace ORB_SLAM
