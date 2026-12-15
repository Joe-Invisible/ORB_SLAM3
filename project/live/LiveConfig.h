#pragma once

#include "LiveTypes.h"
#include "project/filtering/FilterConfig.h"
#include "project/object/ObjectTrackingConfig.h"
#include "project/remote_viewer/RemoteViewerConfig.h"

#include <string>

struct LiveConfig {
    project_filtering::FilterConfig filter;
    project_object::ObjectTrackingConfig objects;
    project_remote_viewer::RemoteViewerConfig remote;
    std::string source = "rtsp";
    LiveSensorMode sensor = LiveSensorMode::MONO;

    std::string rtsp_url;

    bool run_slam = false;
    bool record = false;
    bool viewer = true;

    std::string vocabulary_path;
    std::string settings_path;
    std::string dataset_dir;
    std::string output_dir; // ParseLiveConfig assigns an external default.

    int expected_width = 1280;
    int expected_height = 720;

    // Used by the RTSP + SensorLog mono-inertial source.
    int imu_port = 5555;
    int imu_timeout_ms = 500;

    // Positive means exposure occurred before decoded RTSP frame delivery.
    double camera_time_offset_ms = 0.0;
};

LiveConfig ParseLiveConfig(int argc, char** argv);
std::string LiveUsage();
