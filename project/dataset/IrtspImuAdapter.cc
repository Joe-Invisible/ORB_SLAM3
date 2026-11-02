#include "IrtspImuAdapter.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace {
void validate(const std::vector<RawImuSample>& samples, std::int64_t gap) {
    if (samples.size() < 2) throw std::runtime_error("iRTSP needs both raw IMU streams");
    for (std::size_t i = 0; i < samples.size(); ++i) {
        const auto& s = samples[i];
        if (s.timestamp_ns < 0 || !std::isfinite(s.host_ts) ||
            std::abs(s.host_ts * 1e9 - s.timestamp_ns) > 2.0 ||
            !std::isfinite(s.x) || !std::isfinite(s.y) || !std::isfinite(s.z))
            throw std::runtime_error("Invalid iRTSP raw sample/time");
        if (i && (s.timestamp_ns <= samples[i-1].timestamp_ns ||
                  s.timestamp_ns - samples[i-1].timestamp_ns > gap))
            throw std::runtime_error("iRTSP IMU timestamp regression, duplicate or large gap");
    }
}

std::array<double, 3> value(const std::vector<RawImuSample>& samples,
                            std::int64_t time) {
    auto right = std::lower_bound(samples.begin(), samples.end(), time,
        [](const RawImuSample& s, std::int64_t t) { return s.timestamp_ns < t; });
    if (right != samples.end() && right->timestamp_ns == time)
        return {{right->x, right->y, right->z}};
    if (right == samples.begin() || right == samples.end())
        throw std::runtime_error("iRTSP interpolation would extrapolate");
    const auto& left = *(right - 1);
    const double w = double(time - left.timestamp_ns) /
                     double(right->timestamp_ns - left.timestamp_ns);
    return {{left.x + w*(right->x-left.x), left.y + w*(right->y-left.y),
             left.z + w*(right->z-left.z)}};
}
}

std::vector<ImuSample> AdaptIrtspImu(
    const std::vector<RawImuSample>& gyro,
    const std::vector<RawImuSample>& accel,
    const std::vector<CameraSample>& camera, std::int64_t max_gap_ns) {
    if (max_gap_ns <= 0) throw std::runtime_error("Invalid IMU gap limit");
    validate(gyro, max_gap_ns);
    validate(accel, max_gap_ns);
    if (camera.size() < 2) throw std::runtime_error("Need two camera frames");
    std::vector<std::int64_t> times;
    for (std::size_t i = 0; i < camera.size(); ++i) {
        const auto t = camera[i].timestamp_ns;
        if (t < 0 || (i && t <= camera[i-1].timestamp_ns))
            throw std::runtime_error("Invalid shifted camera timestamps");
        times.push_back(t);
    }
    if (camera.front().timestamp_ns < std::max(gyro.front().timestamp_ns, accel.front().timestamp_ns) ||
        camera.back().timestamp_ns > std::min(gyro.back().timestamp_ns, accel.back().timestamp_ns))
        throw std::runtime_error("Raw IMU does not bracket the complete shifted camera interval");
    for (const auto& s : gyro)
        if (s.timestamp_ns > camera.front().timestamp_ns &&
            s.timestamp_ns < camera.back().timestamp_ns) times.push_back(s.timestamp_ns);
    std::sort(times.begin(), times.end());
    times.erase(std::unique(times.begin(), times.end()), times.end());
    std::vector<ImuSample> output;
    output.reserve(times.size());
    for (const auto t : times) {
        const auto g = value(gyro, t), a = value(accel, t);
        output.push_back({t, g[0], g[1], g[2], -a[0], -a[1], -a[2]});
    }
    return output;
}
