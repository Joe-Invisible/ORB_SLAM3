#include "WindowedBAWindow.h"

#include <map>

#include "KeyFrame.h"
#include "MapPoint.h"

using namespace std;

namespace ORB_SLAM3
{
namespace
{

const size_t kMinObservationsPerPoint = 2;

} // namespace

void AddWindowKeyFrames(WindowedBAWindow& window, double scale, const Eigen::Matrix3d& R_new_map)
{
    for(size_t i = 0; i < window.vpKFs.size(); ++i)
    {
        KeyFrame* pKF = window.vpKFs[i];

        // The camera pose is transformed, and the body pose derived from it
        // with the metric extrinsics.
        const Sophus::SE3d Twc = pKF->GetPoseInverse().cast<double>();
        Eigen::Matrix3d Rwc = R_new_map * Twc.rotationMatrix();
        Eigen::Vector3d twc = scale * (R_new_map * Twc.translation());

        WindowedBAKeyFrame keyFrame;
        keyFrame.pose = ImuCamPose(Rwc, twc, pKF);
        keyFrame.velocity = scale * (R_new_map * pKF->GetVelocity().cast<double>());
        keyFrame.gyroBias = pKF->GetGyroBias().cast<double>();
        keyFrame.accBias = pKF->GetAccBias().cast<double>();
        if(i > 0)
            keyFrame.fromPrevious = pKF->mpImuPreintegrated;
        window.keyFrames.push_back(keyFrame);
    }
}

void AddWindowPoints(WindowedBAWindow& window, double scale, const Eigen::Matrix3d& R_new_map)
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
        window.points.push_back(scale * (R_new_map * entry.first->GetWorldPos().cast<double>()));
        for(WindowedBAObservation& observation : entry.second)
        {
            observation.point = pointIndex;
            window.observations.push_back(observation);
        }
    }
}

} // namespace ORB_SLAM3
