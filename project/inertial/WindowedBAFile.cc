#include "WindowedBAFile.h"

#include <fstream>
#include <stdexcept>

#include <boost/archive/binary_iarchive.hpp>
#include <boost/archive/binary_oarchive.hpp>
#include <boost/serialization/vector.hpp>

#include "CameraModels/KannalaBrandt8.h"
#include "CameraModels/Pinhole.h"

namespace ORB_SLAM3
{
namespace
{

const int kFormatVersion = 2;

template <typename Archive, typename Matrix>
void Transfer(Archive& archive, Matrix& matrix)
{
    archive & boost::serialization::make_array(matrix.data(), matrix.size());
}

// Reads or writes everything but the camera and the preintegrations.
template <typename Archive>
void TransferState(Archive& archive, WindowedBAKeyFrame& keyFrame)
{
    ImuCamPose& pose = keyFrame.pose;
    Transfer(archive, pose.Rwb);
    Transfer(archive, pose.twb);
    Transfer(archive, pose.Rcw[0]);
    Transfer(archive, pose.tcw[0]);
    Transfer(archive, pose.Rbc[0]);
    Transfer(archive, pose.tbc[0]);
    Transfer(archive, pose.Rcb[0]);
    Transfer(archive, pose.tcb[0]);
    Transfer(archive, keyFrame.velocity);
    Transfer(archive, keyFrame.gyroBias);
    Transfer(archive, keyFrame.accBias);
}

template <typename Archive>
void TransferObservation(Archive& archive, WindowedBAObservation& observation)
{
    archive & observation.keyFrame;
    archive & observation.point;
    Transfer(archive, observation.pixel);
    archive & observation.inverseSigma2;
}

std::unique_ptr<GeometricCamera> MakeCamera(unsigned int type, const std::vector<float>& parameters)
{
    std::unique_ptr<GeometricCamera> camera;
    if (type == GeometricCamera::CAM_PINHOLE && parameters.size() == 4)
        camera.reset(new Pinhole(parameters));
    else if (type == GeometricCamera::CAM_FISHEYE && parameters.size() == 8)
        camera.reset(new KannalaBrandt8(parameters));
    else
        throw std::runtime_error("unsupported camera model");
    return camera;
}

ImuCamPose EmptyPose(GeometricCamera* camera)
{
    ImuCamPose pose;
    pose.its = 0;
    pose.bf = 0.0;
    pose.Rcw.resize(1);
    pose.tcw.resize(1);
    pose.Rbc.resize(1);
    pose.tbc.resize(1);
    pose.Rcb.resize(1);
    pose.tcb.resize(1);
    pose.pCamera = {camera};
    pose.Rwb0.setIdentity();
    pose.DR.setIdentity();
    return pose;
}

} // namespace

void SaveWindowedBAFile(const std::string& path, const WindowedBAFile& window)
{
    if (window.keyFrames.empty() || window.timestamps.size() != window.keyFrames.size())
        throw std::runtime_error("incomplete window: " + path);

    GeometricCamera* camera = window.keyFrames.front().pose.pCamera.at(0);
    std::ofstream file(path, std::ios::binary);
    if (!file)
        throw std::runtime_error("cannot write " + path);

    boost::archive::binary_oarchive archive(file);
    int version = kFormatVersion;
    int numKeyFrames = static_cast<int>(window.keyFrames.size());
    int numPoints = static_cast<int>(window.points.size());
    int numObservations = static_cast<int>(window.observations.size());
    archive & version & numKeyFrames & numPoints & numObservations;

    unsigned int cameraType = camera->GetType();
    std::vector<float> parameters;
    for (size_t i = 0; i < camera->size(); ++i)
        parameters.push_back(camera->getParameter(i));
    archive & cameraType & parameters;

    for (int i = 0; i < numKeyFrames; ++i)
    {
        double timestamp = window.timestamps[i];
        archive & timestamp;

        WindowedBAKeyFrame keyFrame = window.keyFrames[i];
        TransferState(archive, keyFrame);

        bool hasImu = keyFrame.fromPrevious != nullptr;
        archive & hasImu;
        if (hasImu)
            archive << *keyFrame.fromPrevious;
    }
    for (Eigen::Vector3d point : window.points)
        Transfer(archive, point);
    for (WindowedBAObservation observation : window.observations)
        TransferObservation(archive, observation);
}

WindowedBAFile LoadWindowedBAFile(const std::string& path)
{
    std::ifstream file(path, std::ios::binary);
    if (!file)
        throw std::runtime_error("cannot read " + path);

    boost::archive::binary_iarchive archive(file);
    int version, numKeyFrames, numPoints, numObservations;
    archive & version & numKeyFrames & numPoints & numObservations;
    if (version != kFormatVersion)
        throw std::runtime_error("unsupported window format: " + path);

    unsigned int cameraType;
    std::vector<float> parameters;
    archive & cameraType & parameters;

    WindowedBAFile window;
    window.camera = MakeCamera(cameraType, parameters);
    window.timestamps.resize(numKeyFrames);
    window.keyFrames.resize(numKeyFrames);
    window.points.resize(numPoints);
    window.observations.resize(numObservations);

    for (int i = 0; i < numKeyFrames; ++i)
    {
        WindowedBAKeyFrame& keyFrame = window.keyFrames[i];
        archive & window.timestamps[i];
        keyFrame.pose = EmptyPose(window.camera.get());
        TransferState(archive, keyFrame);

        bool hasImu;
        archive & hasImu;
        if (hasImu)
        {
            window.preintegrations.emplace_back(new IMU::Preintegrated());
            archive >> *window.preintegrations.back();
            keyFrame.fromPrevious = window.preintegrations.back().get();
        }
    }
    for (Eigen::Vector3d& point : window.points)
        Transfer(archive, point);
    for (WindowedBAObservation& observation : window.observations)
        TransferObservation(archive, observation);
    return window;
}

} // namespace ORB_SLAM3
