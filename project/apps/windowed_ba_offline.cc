// Solves exported windows of the windowed visual-inertial BA again and prints
// one CSV line per window. See PrintUsage for the options.

#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "project/inertial/WindowedBAFile.h"
#include "project/inertial/WindowedInertialBA.h"

using namespace ORB_SLAM3;

namespace
{

struct Arguments
{
    std::vector<std::string> files;
    WindowedBAOptions solver;
    std::string trajectoryDirectory;

    // Solve only the newest part of each window, in seconds. 0 = all of it.
    double lastSeconds = 0.0;

    // Factors on the IMU noise densities stored in the window.
    double gyroNoise = 1.0;
    double accNoise = 1.0;
    double gyroWalk = 1.0;
    double accWalk = 1.0;
};

void PrintUsage()
{
    std::cerr << "Usage: windowed_ba_offline [options] window.bin...\n"
                 "  --gyro-noise F, --acc-noise F   factors on the white noise densities\n"
                 "  --gyro-walk F, --acc-walk F     factors on the bias random walks\n"
                 "  --iterations N                  optimizer iterations (default 10)\n"
                 "  --inertial-huber D              Huber threshold, 0 = none (default 4.1134)\n"
                 "  --reject-outliers               second pass without visual outliers\n"
                 "  --acc-bias-sigma S              prior on the accelerometer bias in m/s^2, 0 = none (default)\n"
                 "  --scale-sigma S                 relative prior on the size of the map, 0 = none (default)\n"
                 "  --fix-gravity                   hold gravity at the map's direction\n"
                 "  --last-seconds S                use only the newest S seconds of each window\n"
                 "  --trajectories DIR              write DIR/<window>.txt with the keyframe positions:\n"
                 "                                  time, map position before, metric position after\n";
}

Arguments ParseArguments(int argc, char** argv)
{
    Arguments arguments;
    for (int i = 1; i < argc; ++i)
    {
        const std::string name = argv[i];
        const auto value = [&]() -> double {
            if (i + 1 >= argc)
                throw std::runtime_error("missing value for " + name);
            return std::stod(argv[++i]);
        };

        if (name == "--gyro-noise")
            arguments.gyroNoise = value();
        else if (name == "--acc-noise")
            arguments.accNoise = value();
        else if (name == "--gyro-walk")
            arguments.gyroWalk = value();
        else if (name == "--acc-walk")
            arguments.accWalk = value();
        else if (name == "--iterations")
            arguments.solver.iterations = static_cast<int>(value());
        else if (name == "--inertial-huber")
            arguments.solver.inertialHuber = value();
        else if (name == "--acc-bias-sigma")
            arguments.solver.accBiasSigma = value();
        else if (name == "--scale-sigma")
            arguments.solver.scaleSigma = value();
        else if (name == "--last-seconds")
            arguments.lastSeconds = value();
        else if (name == "--trajectories" && i + 1 < argc)
            arguments.trajectoryDirectory = argv[++i];
        else if (name == "--fix-gravity")
            arguments.solver.fixGravity = true;
        else if (name == "--reject-outliers")
            arguments.solver.rejectVisualOutliers = true;
        else if (name.rfind("--", 0) == 0)
            throw std::runtime_error("unknown option " + name);
        else
            arguments.files.push_back(name);
    }
    if (arguments.files.empty())
        throw std::runtime_error("no window files");
    return arguments;
}

// Integrates the stored IMU samples again with scaled noise.
void ScaleImuNoise(WindowedBAFile& window, const Arguments& arguments)
{
    const auto square = [](double factor) { return static_cast<float>(factor * factor); };
    for (const auto& preintegrated : window.preintegrations)
    {
        preintegrated->Nga.diagonal().head<3>() *= square(arguments.gyroNoise);
        preintegrated->Nga.diagonal().tail<3>() *= square(arguments.accNoise);
        preintegrated->NgaWalk.diagonal().head<3>() *= square(arguments.gyroWalk);
        preintegrated->NgaWalk.diagonal().tail<3>() *= square(arguments.accWalk);
        preintegrated->Reintegrate();
    }
}

// Drops the keyframes before the given time, and the points that fewer than two
// of the others observe.
void DropKeyFramesBefore(WindowedBAFile& window, double time)
{
    int numDropped = 0;
    while (window.timestamps[numDropped] < time)
        ++numDropped;
    window.timestamps.erase(window.timestamps.begin(), window.timestamps.begin() + numDropped);
    window.keyFrames.erase(window.keyFrames.begin(), window.keyFrames.begin() + numDropped);
    window.keyFrames.front().fromPrevious = nullptr;

    std::vector<int> numObservations(window.points.size(), 0);
    for (const WindowedBAObservation& observation : window.observations)
    {
        if (observation.keyFrame >= numDropped)
            ++numObservations[observation.point];
    }

    std::vector<int> newIndex(window.points.size(), -1);
    std::vector<Eigen::Vector3d> points;
    for (size_t i = 0; i < window.points.size(); ++i)
    {
        if (numObservations[i] < 2)
            continue;
        newIndex[i] = static_cast<int>(points.size());
        points.push_back(window.points[i]);
    }

    std::vector<WindowedBAObservation> observations;
    for (WindowedBAObservation observation : window.observations)
    {
        if (observation.keyFrame < numDropped || newIndex[observation.point] < 0)
            continue;
        observation.keyFrame -= numDropped;
        observation.point = newIndex[observation.point];
        observations.push_back(observation);
    }
    window.points = points;
    window.observations = observations;
}

double PathLength(const std::vector<WindowedBAKeyFrame>& keyFrames)
{
    double length = 0.0;
    for (size_t i = 1; i < keyFrames.size(); ++i)
        length += (keyFrames[i].pose.twb - keyFrames[i - 1].pose.twb).norm();
    return length;
}

std::vector<Eigen::Vector3d> Positions(const std::vector<WindowedBAKeyFrame>& keyFrames)
{
    std::vector<Eigen::Vector3d> positions;
    for (const WindowedBAKeyFrame& keyFrame : keyFrames)
        positions.push_back(keyFrame.pose.twb);
    return positions;
}

std::vector<Eigen::Quaterniond> Orientations(const std::vector<WindowedBAKeyFrame>& keyFrames)
{
    std::vector<Eigen::Quaterniond> orientations;
    for (const WindowedBAKeyFrame& keyFrame : keyFrames)
        orientations.push_back(Eigen::Quaterniond(keyFrame.pose.Rwb).normalized());
    return orientations;
}

void WriteQuaternion(std::ostream& stream, const Eigen::Quaterniond& q)
{
    stream << ' ' << q.x() << ' ' << q.y() << ' ' << q.z() << ' ' << q.w();
}

// One line per keyframe: time, position before, metric position after (both
// in the visual frame of the map), then the body orientations before and
// after as quaternions x y z w.
void WriteTrajectory(const std::string& path, const std::vector<double>& timestamps,
                     const std::vector<Eigen::Vector3d>& before, const std::vector<Eigen::Vector3d>& after,
                     const std::vector<Eigen::Quaterniond>& orientationsBefore,
                     const std::vector<Eigen::Quaterniond>& orientationsAfter, double scale)
{
    std::ofstream file(path);
    file << std::setprecision(12);
    for (size_t i = 0; i < timestamps.size(); ++i)
    {
        file << timestamps[i] << ' ' << before[i].transpose() << ' ' << (scale * after[i]).transpose();
        WriteQuaternion(file, orientationsBefore[i]);
        WriteQuaternion(file, orientationsAfter[i]);
        file << '\n';
    }
    if (!file)
        throw std::runtime_error("cannot write " + path);
}

} // namespace

int main(int argc, char** argv)
{
    try
    {
        const Arguments arguments = ParseArguments(argc, argv);

        // path_before is in the units of the map; path_after is metric.
        std::cout << "t_start,t_end,keyframes,points,path_before,path_after,scale,rel_sigma,"
                     "imu_chi2,imu_chi2_median,chi2_rotation,chi2_velocity,chi2_position,"
                     "visual_chi2,visual_outliers,acc_bias_x,acc_bias_y,acc_bias_z,cost,"
                     "gravity_x,gravity_y,gravity_z\n";
        for (const std::string& file : arguments.files)
        {
            WindowedBAFile window = LoadWindowedBAFile(file);
            if (arguments.lastSeconds > 0.0)
                DropKeyFramesBefore(window, window.timestamps.back() - arguments.lastSeconds);
            ScaleImuNoise(window, arguments);

            const std::vector<Eigen::Vector3d> positionsBefore = Positions(window.keyFrames);
            const std::vector<Eigen::Quaterniond> orientationsBefore = Orientations(window.keyFrames);
            const double pathBefore = PathLength(window.keyFrames);
            const WindowedBAResult result = SolveWindowedInertialBA(window.keyFrames, window.points,
                                                                    window.observations, arguments.solver);
            if (!result.valid)
            {
                std::cerr << "failed: " << file << "\n";
                continue;
            }

            if (!arguments.trajectoryDirectory.empty())
            {
                const std::string name = file.substr(file.find_last_of('/') + 1);
                WriteTrajectory(arguments.trajectoryDirectory + "/" + name + ".txt", window.timestamps,
                                positionsBefore, Positions(window.keyFrames), orientationsBefore,
                                Orientations(window.keyFrames), result.scale);
            }

            const Eigen::Vector3d bias = window.keyFrames.back().accBias;
            // Unit gravity direction in the visual frame of the map.
            const Eigen::Vector3d gravity = result.Rwg * Eigen::Vector3d(0.0, 0.0, -1.0);
            std::cout << window.timestamps.front() << ',' << window.timestamps.back() << ','
                      << window.keyFrames.size() << ',' << window.points.size() << ',' << pathBefore << ','
                      << PathLength(window.keyFrames) * result.scale << ',' << result.scale << ','
                      << result.relativeScaleSigma << ',' << result.imuChi2PerComponent << ','
                      << result.imuChi2Median << ',' << result.imuChi2Parts.x() << ',' << result.imuChi2Parts.y()
                      << ',' << result.imuChi2Parts.z() << ',' << result.visualChi2PerComponent << ','
                      << result.visualOutlierShare << ',' << bias.x() << ',' << bias.y() << ',' << bias.z() << ','
                      << result.finalCost << ',' << gravity.x() << ',' << gravity.y() << ',' << gravity.z()
                      << '\n';
        }
    }
    catch (const std::exception& error)
    {
        std::cerr << "windowed_ba_offline: " << error.what() << "\n";
        PrintUsage();
        return 1;
    }
    return 0;
}
