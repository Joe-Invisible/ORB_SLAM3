#pragma once

#include <cstdint>
#include <string>
#include <vector>

// One row of camera.csv: "timestamp_ns,filename[,...]" plus optional columns
// found by header name:
//   depth_filename  registered depth image, for RGB-D replay;
//   right_filename  right image of a stereo pair, for stereo replay.
// A right image is assumed to be captured at the row's timestamp (hardware-
// synchronised pair, e.g. KITTI) and rectified together with the left image;
// the reader does not check either assumption.
struct CameraSample {
    std::int64_t timestamp_ns;
    std::string filename;
    std::string depth_filename;
    std::string right_filename;
};

struct ImuSample {
    std::int64_t timestamp_ns;
    double gyro_x, gyro_y, gyro_z;
    double accel_x, accel_y, accel_z;
};

// Independent raw measurements; never implicitly paired or interpolated.
struct RawImuSample {
    std::int64_t timestamp_ns;
    double host_ts;
    double x, y, z;
};

// Generic reader for the native dataset format. It knows nothing about
// ORB-SLAM3; adapters can consume the same data for other algorithms later.
class DatasetReader {
public:
    explicit DatasetReader(const std::string& dataset_dir);

    const std::string& datasetDir() const { return dataset_dir_; }
    const std::vector<CameraSample>& camera() const { return camera_; }
    const std::vector<ImuSample>& imu() const { return imu_; }
    const std::vector<RawImuSample>& rawGyro() const { return raw_gyro_; }
    const std::vector<RawImuSample>& rawAccel() const { return raw_accel_; }
    bool hasRawImu() const { return !raw_gyro_.empty() || !raw_accel_.empty(); }
    bool hasImu() const { return !imu_.empty(); }

    std::string absolutePath(const std::string& relative_path) const;

private:
    static std::vector<CameraSample> loadCameraCsv(const std::string& path);
    static std::vector<ImuSample> loadImuCsvIfPresent(const std::string& path);
    static void validateCamera(const std::vector<CameraSample>& camera);
    static void validateImu(const std::vector<ImuSample>& imu);

    static std::vector<RawImuSample> loadRawCsv(const std::string& path);

    std::vector<RawImuSample> raw_gyro_, raw_accel_;
    std::string dataset_dir_;
    std::vector<CameraSample> camera_;
    std::vector<ImuSample> imu_;
};
