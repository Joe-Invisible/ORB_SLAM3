#include "ReprojectionLogger.h"
#include "ReprojectionError.h"

#include "Atlas.h"
#include "Frame.h"
#include "KeyFrame.h"
#include "MapPoint.h"

#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>

namespace project_analysis {
namespace {

bool Enabled() {
    static const bool enabled = []() {
        const char* value = std::getenv("ORB_SLAM3_REPROJECTION_LOG");
        return value && std::string(value) == "1";
    }();
    return enabled;
}

void WriteError(std::ostream& output, const ReprojectionError& error) {
    output << ',' << error.valid << ',' << error.usesDepth << ','
           << error.u << ',' << error.v << ',' << error.du << ',' << error.dv << ','
           << error.norm << ',' << error.chi2Mono << ',' << error.rightU << ','
           << error.rightError << ',' << error.chi2Full << '\n';
}

const char* ErrorColumns() {
    return ",valid,uses_depth_edge,u_projected,v_projected,error_u_px,error_v_px,"
           "error_norm_px,chi2_2d,u_right_projected,error_right_px,chi2_full\n";
}

class TrackingLog {
public:
    TrackingLog() : observations("reprojection_tracking.csv"), frames("reprojection_frames.csv") {
        if (!observations || !frames) {
            throw std::runtime_error("Cannot open reprojection diagnostic logs");
        }
        observations << "timestamp,frame_id,map_id,tracking_state,feature_id,map_point_id,"
                     << "observations,is_bad,is_outlier,octave,u_observed,v_observed,"
                     << "u_right_observed,inverse_variance,world_x,world_y,world_z,camera_z"
                     << ErrorColumns();
        frames << "timestamp,frame_id,map_id,tracking_state,has_pose,features,"
               << "associated_points,camera_x,camera_y,camera_z,qx,qy,qz,qw\n";
        observations << std::setprecision(17);
        frames << std::setprecision(17);
    }

    std::ofstream observations;
    std::ofstream frames;
};

}  // namespace

void LogTrackingReprojection(ORB_SLAM3::Frame& frame, int trackingState, long mapId) {
    if (!Enabled() || !frame.mpCamera || frame.mpCamera2 ||
        frame.mpCamera->GetType() != ORB_SLAM3::GeometricCamera::CAM_PINHOLE) {
        return;
    }
    static TrackingLog log;
    const PinholeCalibration camera{frame.mpCamera->getParameter(0), frame.mpCamera->getParameter(1),
                                     frame.mpCamera->getParameter(2), frame.mpCamera->getParameter(3), frame.mbf};
    const bool hasPose = frame.HasPose();
    const Sophus::SE3f pose = hasPose ? frame.GetPose() : Sophus::SE3f();
    size_t associated = 0;
    for (size_t feature = 0; feature < frame.mvKeysUn.size(); ++feature) {
        if (feature >= frame.mvpMapPoints.size() || !frame.mvpMapPoints[feature]) {
            continue;
        }
        ++associated;
        auto* point = frame.mvpMapPoints[feature];
        const auto& key = frame.mvKeysUn[feature];
        const Eigen::Vector3d world = point->GetWorldPos().cast<double>();
        const Eigen::Vector3d projectedPoint = pose.cast<double>() * world;
        const double rightU = feature < frame.mvuRight.size() ? frame.mvuRight[feature] : -1;
        const double inverseVariance = frame.mvInvLevelSigma2.at(key.octave);
        ReprojectionError error;
        if (hasPose) {
            error = ComputeReprojectionError(camera, projectedPoint, key.pt.x, key.pt.y,
                                              rightU, inverseVariance);
        }
        const bool outlier = feature < frame.mvbOutlier.size() && frame.mvbOutlier[feature];
        log.observations << frame.mTimeStamp << ',' << frame.mnId << ',' << mapId << ','
                         << trackingState << ',' << feature << ',' << point->mnId << ','
                         << point->Observations() << ',' << point->isBad() << ',' << outlier << ','
                         << key.octave << ',' << key.pt.x << ',' << key.pt.y << ',' << rightU << ','
                         << inverseVariance << ',' << world.x() << ',' << world.y() << ',' << world.z()
                         << ',' << projectedPoint.z();
        WriteError(log.observations, error);
    }
    const Sophus::SE3f cameraPose = pose.inverse();
    const auto& position = cameraPose.translation();
    const auto orientation = cameraPose.unit_quaternion();
    log.frames << frame.mTimeStamp << ',' << frame.mnId << ',' << mapId << ',' << trackingState << ','
               << hasPose << ',' << frame.N << ',' << associated << ','
               << position.x() << ',' << position.y() << ',' << position.z() << ','
               << orientation.x() << ',' << orientation.y() << ',' << orientation.z() << ',' << orientation.w() << '\n';
    log.observations.flush();
    log.frames.flush();
    if (!log.observations || !log.frames) {
        throw std::runtime_error("Failed writing reprojection diagnostic logs");
    }
}

void LogFinalMapReprojection(ORB_SLAM3::Atlas& atlas) {
    if (!Enabled()) {
        return;
    }
    std::ofstream output("reprojection_keyframes.csv");
    if (!output) {
        throw std::runtime_error("Cannot open final map reprojection log");
    }
    output << "timestamp,keyframe_id,map_id,feature_id,map_point_id,observations,octave,"
           << "u_observed,v_observed,u_right_observed,inverse_variance,world_x,world_y,world_z,camera_z"
           << ErrorColumns() << std::setprecision(17);
    for (auto* map : atlas.GetAllMaps()) {
        if (!map || map->IsBad()) {
            continue;
        }
        for (auto* keyframe : map->GetAllKeyFrames()) {
            if (!keyframe || keyframe->isBad() || !keyframe->mpCamera || keyframe->mpCamera2 ||
                keyframe->mpCamera->GetType() != ORB_SLAM3::GeometricCamera::CAM_PINHOLE) {
                continue;
            }
            const PinholeCalibration camera{keyframe->fx, keyframe->fy, keyframe->cx, keyframe->cy, keyframe->mbf};
            const auto pose = keyframe->GetPose().cast<double>();
            const auto matches = keyframe->GetMapPointMatches();
            for (size_t feature = 0; feature < keyframe->mvKeysUn.size(); ++feature) {
                if (feature >= matches.size() || !matches[feature] || matches[feature]->isBad()) {
                    continue;
                }
                auto* point = matches[feature];
                const auto& key = keyframe->mvKeysUn[feature];
                const Eigen::Vector3d world = point->GetWorldPos().cast<double>();
                const Eigen::Vector3d projectedPoint = pose * world;
                const double rightU = keyframe->mvuRight[feature];
                const double inverseVariance = keyframe->mvInvLevelSigma2.at(key.octave);
                const auto error = ComputeReprojectionError(camera, projectedPoint, key.pt.x, key.pt.y,
                                                             rightU, inverseVariance);
                output << keyframe->mTimeStamp << ',' << keyframe->mnId << ',' << map->GetId() << ','
                       << feature << ',' << point->mnId << ',' << point->Observations() << ',' << key.octave
                       << ',' << key.pt.x << ',' << key.pt.y << ',' << rightU << ',' << inverseVariance
                       << ',' << world.x() << ',' << world.y() << ',' << world.z() << ',' << projectedPoint.z();
                WriteError(output, error);
            }
        }
    }
    output.close();
    if (!output) {
        throw std::runtime_error("Failed writing final map reprojection log");
    }
}

}  // namespace project_analysis
