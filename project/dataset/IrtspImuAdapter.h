#pragma once

#include "DatasetReader.h"

// Explicit, derived SLAM input. The DatasetReader's raw samples are unchanged.
// Retain gyro sample times and add camera boundary times. Interpolate each
// stream separately, convert Apple acceleration to specific force exactly once.
std::vector<ImuSample> AdaptIrtspImu(
    const std::vector<RawImuSample>& gyro,
    const std::vector<RawImuSample>& accel,
    const std::vector<CameraSample>& shifted_camera,
    std::int64_t max_gap_ns);
