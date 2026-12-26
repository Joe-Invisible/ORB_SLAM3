#include <System.h>
#include "ImuTypes.h"

#include "DatasetReader.h"
#include "IrtspImuAdapter.h"
#include "project/filtering/FilterConfig.h"
#include "project/object/ObjectTrackingConfig.h"
#include "project/remote_viewer/RemoteViewerConfig.h"
#include <memory>

#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <csignal>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <thread>
#include <vector>

namespace {
volatile std::sig_atomic_t running = 1;
void stop(int) { running = 0; }

enum SensorMode {
    SENSOR_MONO,
    SENSOR_MONO_IMU,
    SENSOR_STEREO,
    SENSOR_STEREO_IMU,
    SENSOR_RGBD
};

bool UsesImu(SensorMode sensor) {
    return sensor == SENSOR_MONO_IMU || sensor == SENSOR_STEREO_IMU;
}

bool UsesStereo(SensorMode sensor) {
    return sensor == SENSOR_STEREO || sensor == SENSOR_STEREO_IMU;
}

struct Args {
    std::string vocabulary;
    std::string settings;
    std::string dataset;
    std::string output_dir = std::string(std::getenv("SLAM_RESULTS_ROOT") ?
        std::getenv("SLAM_RESULTS_ROOT") : ORB_PROJECT_RESULTS_ROOT) + "/dataset_results";
    SensorMode sensor = SENSOR_MONO;
    bool realtime = true;
    bool viewer = true;
    bool irtsp = false;
    bool absolute_timestamps = false;
    project_filtering::FilterConfig filter;
    project_object::ObjectTrackingConfig objects;
    project_remote_viewer::RemoteViewerConfig remote;
    bool check_atlas = false;
    bool resave_atlas = false;
};

ORB_SLAM3::System::eSensor NativeSensor(SensorMode sensor) {
    switch (sensor) {
    case SENSOR_MONO:
        return ORB_SLAM3::System::MONOCULAR;
    case SENSOR_MONO_IMU:
        return ORB_SLAM3::System::IMU_MONOCULAR;
    case SENSOR_STEREO:
        return ORB_SLAM3::System::STEREO;
    case SENSOR_STEREO_IMU:
        return ORB_SLAM3::System::IMU_STEREO;
    case SENSOR_RGBD:
        return ORB_SLAM3::System::RGBD;
    }
    throw std::logic_error("Unhandled sensor mode");
}

const char* SensorName(SensorMode sensor) {
    switch (sensor) {
    case SENSOR_MONO:
        return "monocular";
    case SENSOR_MONO_IMU:
        return "monocular-inertial";
    case SENSOR_STEREO:
        return "stereo";
    case SENSOR_STEREO_IMU:
        return "stereo-inertial";
    case SENSOR_RGBD:
        return "RGB-D";
    }
    throw std::logic_error("Unhandled sensor mode");
}

std::string joinPath(const std::string& a, const std::string& b) {
    if (a.empty()) return b;
    if (a[a.size() - 1] == '/') return a + b;
    return a + "/" + b;
}

void makeDirectories(const std::string& path) {
    if (path.empty()) return;
    std::string current;
    if (path[0] == '/') current = "/";
    std::size_t start = (path[0] == '/') ? 1 : 0;
    while (start <= path.size()) {
        const std::size_t slash = path.find('/', start);
        const std::string part = path.substr(start, slash - start);
        if (!part.empty()) {
            if (!current.empty() && current[current.size() - 1] != '/') current += '/';
            current += part;
            if (::mkdir(current.c_str(), 0755) != 0 && errno != EEXIST) {
                throw std::runtime_error("mkdir(" + current + ") failed: " + std::strerror(errno));
            }
        }
        if (slash == std::string::npos) break;
        start = slash + 1;
    }
}

Args parseArgs(int argc, char** argv) {
    if (argc < 4) {
        throw std::runtime_error(
            "Usage: orbslam_dataset_player VOCAB SETTINGS DATASET "
            "[--sensor mono|mono-imu|stereo|stereo-imu|rgbd] [--absolute-timestamps] [--realtime|--fast] "
            "[--no-viewer] [--output-dir DIR] [--imu-adapter irtsp] [--mask-cache DIR | --semantic-model FILE] [--observe-masks|--async-semantics] "
            "[--object-tracking [--object-matcher box_iou|gaussian] [--object-min-iou X] "
            "[--object-max-misses N] [--object-max-frame-gap N] [--object-queue N] "
            "[--object-birth-score X] [--object-gate X] [--object-accel-noise X] "
            "[--object-half-thickness X] [--object-max-position-sigma X] "
            "[--object-appearance none|colour [--object-colour-max-distance X] "
            "[--object-colour-sigma X]]] "
            "[--remote-viewer [--remote-viewer-port N] [--remote-viewer-fps X]] "
            "[--check-atlas|--resave-atlas]");
    }

    Args a;
    a.vocabulary = argv[1];
    a.settings = argv[2];
    a.dataset = argv[3];

    for (int i = 4; i < argc; ++i) {
        if (a.filter.consumeArgument(argc, argv, i)) {
            continue;
        }
        if (a.objects.consumeArgument(argc, argv, i)) {
            continue;
        }
        if (a.remote.consumeArgument(argc, argv, i)) {
            continue;
        }
        const std::string arg = argv[i];
        if (arg == "--sensor") {
            if (++i >= argc)
                throw std::runtime_error("--sensor requires mono, mono-imu, stereo, stereo-imu or rgbd");
            const std::string mode = argv[i];
            if (mode == "mono") a.sensor = SENSOR_MONO;
            else if (mode == "mono-imu") a.sensor = SENSOR_MONO_IMU;
            else if (mode == "stereo") a.sensor = SENSOR_STEREO;
            else if (mode == "stereo-imu") a.sensor = SENSOR_STEREO_IMU;
            else if (mode == "rgbd") a.sensor = SENSOR_RGBD;
            else throw std::runtime_error("Unknown sensor mode: " + mode);
        } else if (arg == "--absolute-timestamps") {
            a.absolute_timestamps = true;
        } else if (arg == "--realtime") {
            a.realtime = true;
        } else if (arg == "--fast") {
            a.realtime = false;
        } else if (arg == "--no-viewer") {
            a.viewer = false;
        } else if (arg == "--check-atlas") {
            a.check_atlas = true;
        } else if (arg == "--resave-atlas") {
            a.resave_atlas = true;
        } else if (arg == "--imu-adapter") {
            if (++i >= argc || std::string(argv[i]) != "irtsp")
                throw std::runtime_error("--imu-adapter requires irtsp");
            a.irtsp = true;
        } else if (arg == "--output-dir") {
            if (++i >= argc) throw std::runtime_error("--output-dir requires a path");
            a.output_dir = argv[i];
        } else {
            throw std::runtime_error("Unknown argument: " + arg);
        }
    }
    a.filter.validate();
    a.objects.validate(a.filter.asyncSemantics, a.sensor == SENSOR_RGBD);
    a.remote.validate();
    if (a.remote.enabled) {
        // The browser takes the place of the local Pangolin and OpenCV windows.
        a.viewer = false;
    }
    if (a.irtsp && a.sensor != SENSOR_MONO_IMU)
        throw std::runtime_error("The iRTSP IMU adapter requires --sensor mono-imu");
    // Tracking::GrabImageStereo has neither the exclusion-mask path nor the
    // async semantics hooks, so these options would be silently ignored.
    const bool semanticOptions =
        a.filter.enabled() || a.filter.asyncSemantics || a.objects.enabled;
    if (UsesStereo(a.sensor) && semanticOptions)
        throw std::runtime_error("Semantic filtering and object tracking are not supported in stereo modes");
    if (a.check_atlas && a.resave_atlas)
        throw std::runtime_error("Select --check-atlas or --resave-atlas");
    return a;
}

inline double secondsFrom(std::int64_t timestamp_ns, std::int64_t origin_ns) {
    return static_cast<double>(timestamp_ns - origin_ns) * 1e-9;
}

} // namespace

int main(int argc, char** argv) {
    try {
        const Args args = parseArgs(argc, argv);
        std::signal(SIGINT, stop);
        std::signal(SIGTERM, stop);
        if (args.check_atlas || args.resave_atlas) {
            cv::FileStorage settings(args.settings, cv::FileStorage::READ);
            const auto load = settings["System.LoadAtlasFromFile"];
            const auto save = settings["System.SaveAtlasToFile"];
            const bool saving = !save.empty() && save.isString() && !save.string().empty();
            if (!settings.isOpened() || load.empty() || !load.isString() || load.string().empty())
                throw std::runtime_error("Atlas check/resave requires LoadAtlasFromFile");
            if (args.check_atlas && saving)
                throw std::runtime_error("--check-atlas requires no SaveAtlasToFile");
            if (args.resave_atlas && (!saving || load.string() == save.string()))
                throw std::runtime_error("--resave-atlas requires distinct load and save stems");
            ORB_SLAM3::System slam(args.vocabulary, args.settings,
                NativeSensor(args.sensor), false);
            slam.Shutdown();
            std::cout << (args.resave_atlas ? "Atlas resave completed; no recording processed.\n" :
                          "Atlas load check passed; no recording processed or Atlas modified.\n");
            return EXIT_SUCCESS;
        }
        const DatasetReader dataset(args.dataset);
        std::vector<CameraSample> camera = dataset.camera();
        std::vector<ImuSample> imu = dataset.imu();
        int expected_width = 0, expected_height = 0;
        std::int64_t shift_ns = 0;
        if (args.irtsp) {
            if (!imu.empty()) throw std::runtime_error("iRTSP adapter requires native raw data without imu.csv");
            cv::FileStorage settings(args.settings, cv::FileStorage::READ);
            if (!settings.isOpened() || settings["Irtsp.CameraToImuShiftSeconds"].empty() ||
                settings["Irtsp.MaxImuGapSeconds"].empty() ||
                settings["Irtsp.AppleRawAcceleration"].empty() ||
                int(settings["Irtsp.AppleRawAcceleration"]) != 1)
                throw std::runtime_error("Use a calibrated iRTSP settings file with explicit input conventions");
            const double shift_s = settings["Irtsp.CameraToImuShiftSeconds"];
            const double gap_s = settings["Irtsp.MaxImuGapSeconds"];
            if (!std::isfinite(shift_s) || std::abs(shift_s) > .1 ||
                !std::isfinite(gap_s) || gap_s <= 0 || gap_s > .1)
                throw std::runtime_error("Invalid iRTSP time shift/gap settings");
            expected_width = int(settings["Camera.width"]);
            expected_height = int(settings["Camera.height"]);
            if (expected_width <= 0 || expected_height <= 0)
                throw std::runtime_error("Missing calibrated image dimensions");
            shift_ns = std::llround(shift_s * 1e9);
            for (auto& frame : camera) frame.timestamp_ns += shift_ns;
            imu = AdaptIrtspImu(dataset.rawGyro(), dataset.rawAccel(), camera,
                                std::llround(gap_s * 1e9));
            std::cout << "iRTSP: t_camera += " << std::setprecision(12) << shift_s
                      << " s; specific force = -Apple raw acceleration; gyro unchanged.\n"
                      << "Separate linear interpolation at gyro times and camera boundaries; no extrapolation.\n";
        }

        if (UsesImu(args.sensor) && imu.empty()) {
            throw std::runtime_error(
                dataset.hasRawImu() ?
                "Dataset contains independent raw gyro/accel; select --imu-adapter irtsp with calibrated iRTSP settings." :
                std::string(SensorName(args.sensor)) +
                    " mode requested, but this dataset has no IMU stream");
        }

        if (UsesStereo(args.sensor)) {
            for (const CameraSample& frame : camera) {
                if (frame.right_filename.empty()) {
                    throw std::runtime_error("Stereo needs a right_filename column in camera.csv");
                }
            }
        }

        const std::int64_t origin_ns = args.absolute_timestamps ? 0 :
            UsesImu(args.sensor)
                ? std::min(camera.front().timestamp_ns, imu.front().timestamp_ns)
                : camera.front().timestamp_ns;

        std::cout << "Loaded " << camera.size() << " camera frames";
        if (!imu.empty()) std::cout << " and " << imu.size() << " IMU samples";
        std::cout << "\nSensor mode: "
                  << SensorName(args.sensor)
                  << "\nPlayback: " << (args.realtime ? "realtime" : "fast/unthrottled")
                  << "\nTimestamp origin: " << origin_ns << " ns\n";

        if (!UsesImu(args.sensor) && !imu.empty()) {
            std::cout << "IMU stream present but intentionally ignored in "
                      << SensorName(args.sensor) << " mode.\n";
        }

        makeDirectories(args.output_dir);
        std::ofstream statistics(joinPath(args.output_dir, "tracking.csv"));
        if (!statistics) throw std::runtime_error("Cannot create tracking.csv");
        statistics << "frame,source_timestamp_ns,slam_timestamp_s,imu_count,state,track_ms\n";
        std::ofstream adapted;
        if (args.irtsp) {
            adapted.open(joinPath(args.output_dir, "adapted_imu.csv"));
            if (!adapted) throw std::runtime_error("Cannot create adapted_imu.csv");
            adapted << "timestamp_ns,gx,gy,gz,fx,fy,fz\n" << std::setprecision(17);
            for (const auto& m : imu)
                adapted << m.timestamp_ns << ',' << m.gyro_x << ',' << m.gyro_y << ',' << m.gyro_z
                        << ',' << m.accel_x << ',' << m.accel_y << ',' << m.accel_z << '\n';
            adapted.close();
            if (!adapted) throw std::runtime_error("Failed writing adapted_imu.csv");
        }

        const ORB_SLAM3::System::eSensor orb_sensor = NativeSensor(args.sensor);

        auto filter = args.filter.create();
        std::ofstream filterLog;
        if (filter) {
            args.filter.writeMetadata(joinPath(args.output_dir, "filter_config.json"));
        }
        if (filter && !args.filter.asyncSemantics) {
            filterLog.open(joinPath(args.output_dir, "filtering.csv"));
            if (!filterLog) {
                throw std::runtime_error("Cannot write filtering.csv");
            }
            filterLog << "frame,source_timestamp_ns,detected,excluded,retained,mode,filter_ms\n";
        }

        ORB_SLAM3::System slam(args.vocabulary, args.settings, orb_sensor, args.viewer);
        if (args.filter.asyncSemantics) {
            slam.EnableAsyncSemantics(std::move(filter), args.output_dir,
                                      args.viewer || args.remote.enabled);
        }

        // Tracking also holds the sink; this handle stops it after shutdown.
        const std::shared_ptr<project_object::ObjectTracking> objectTracking =
            args.objects.create(args.output_dir, args.viewer || args.remote.enabled);
        if (objectTracking) {
            args.objects.writeMetadata(joinPath(args.output_dir, "object_tracking_config.json"));
            slam.SetObjectObservationSink(objectTracking);
        }

        // Null unless --remote-viewer. Stopped after shutdown, before saving.
        std::unique_ptr<project_remote_viewer::RemoteViewer> remoteViewer = args.remote.start(slam);
        if (remoteViewer) {
            // Ctrl+C while waiting ends the run through the playback loop.
            args.remote.waitForViewer(*remoteViewer, []() { return running != 0; });
        }

        std::size_t imu_index = 0;
        if (UsesImu(args.sensor) && !args.irtsp) {
            if (imu.front().timestamp_ns > camera.front().timestamp_ns) {
                std::cerr << "WARNING: IMU begins after the first camera frame. "
                             "Visual-inertial initialization may be weakened.\n";
            }
            while (imu_index < imu.size() &&
                   imu[imu_index].timestamp_ns <= camera.front().timestamp_ns) {
                ++imu_index;
            }
            if (imu_index > 0) --imu_index;
        }

        std::vector<ORB_SLAM3::IMU::Point> imu_batch;
        double total_track_s = 0.0;

        std::size_t processed = 0;
        for (std::size_t i = 0; i < camera.size() && running; ++i) {
            const std::string image_path = dataset.absolutePath(camera[i].filename);
            cv::Mat image = cv::imread(image_path, cv::IMREAD_UNCHANGED);
            if (image.empty()) {
                throw std::runtime_error("Cannot load image " + image_path);
            }
            if (args.irtsp && (image.cols != expected_width || image.rows != expected_height))
                throw std::runtime_error("Image dimensions disagree with calibrated iRTSP settings; restart landscape");

            cv::Mat depth;
            if (args.sensor == SENSOR_RGBD) {
                if (camera[i].depth_filename.empty()) {
                    throw std::runtime_error("RGB-D needs a depth_filename column in camera.csv");
                }
                depth = cv::imread(dataset.absolutePath(camera[i].depth_filename), cv::IMREAD_UNCHANGED);
                if (depth.empty() || depth.size() != image.size() || depth.channels() != 1) {
                    throw std::runtime_error("Depth must be readable, single-channel and registered to color");
                }
            }

            // The right image shares the left image's timestamp (see CameraSample).
            cv::Mat right;
            if (UsesStereo(args.sensor)) {
                const std::string right_path = dataset.absolutePath(camera[i].right_filename);
                right = cv::imread(right_path, cv::IMREAD_UNCHANGED);
                if (right.empty()) {
                    throw std::runtime_error("Cannot load right image " + right_path);
                }
                if (right.size() != image.size() || right.type() != image.type()) {
                    throw std::runtime_error("Right image differs in size or type from the left: " +
                                             right_path);
                }
            }

            const double frame_time_s = secondsFrom(camera[i].timestamp_ns, origin_ns);
            imu_batch.clear();

            if (UsesImu(args.sensor) && (i > 0 || args.irtsp)) {
                while (imu_index < imu.size() &&
                       imu[imu_index].timestamp_ns <= camera[i].timestamp_ns) {
                    const ImuSample& m = imu[imu_index];
                    imu_batch.push_back(ORB_SLAM3::IMU::Point(
                        m.accel_x, m.accel_y, m.accel_z,
                        m.gyro_x, m.gyro_y, m.gyro_z,
                        secondsFrom(m.timestamp_ns, origin_ns)));
                    ++imu_index;
                }
            }

            const std::chrono::steady_clock::time_point begin =
                std::chrono::steady_clock::now();

            // with --async-semantics, filter is nullptr after 
            // EnableAsyncSemantics, so no blocking segmentation.
            if (filter) {
                auto result = filter->process({image, camera[i].filename,
                                               dataset.camera()[i].timestamp_ns});
                const double filterMs = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - begin).count();
                project_filtering::FeatureFilterStats stats;
                if (args.sensor == SENSOR_RGBD) {
                    slam.TrackRGBD(image, depth, frame_time_s, {}, image_path,
                                   result.exclusionMask, !args.filter.observeOnly, &stats);
                } else {
                    slam.TrackMonocular(image, frame_time_s, imu_batch, image_path,
                                        result.exclusionMask, !args.filter.observeOnly, &stats);
                }
                filterLog << i << ',' << dataset.camera()[i].timestamp_ns << ','
                          << stats.detected << ',' << stats.excluded << ',' << stats.retained << ','
                          << (args.filter.observeOnly ? "observe" : "reject") << ',' << filterMs << '\n';
            } else if (args.sensor == SENSOR_RGBD) {
                slam.TrackRGBD(image, depth, frame_time_s);
            } else if (UsesStereo(args.sensor)) {
                // imu_batch stays empty in stereo-only mode.
                slam.TrackStereo(image, right, frame_time_s, imu_batch);
            } else if (args.sensor == SENSOR_MONO) {
                slam.TrackMonocular(image, frame_time_s);
            } else {
                slam.TrackMonocular(image, frame_time_s, imu_batch);
            }

            const std::chrono::steady_clock::time_point end =
                std::chrono::steady_clock::now();
            const double track_s =
                std::chrono::duration_cast<std::chrono::duration<double> >(end - begin).count();
            total_track_s += track_s;
            ++processed;
            statistics << i << ',' << dataset.camera()[i].timestamp_ns << ','
                       << std::setprecision(17) << frame_time_s << ',' << imu_batch.size()
                       << ',' << slam.GetTrackingState() << ',' << track_s * 1000.0 << '\n';
            if ((i + 1) % 30 == 0) {
                statistics.flush();
                if (filter) {
                    filterLog.flush();
                }
            }

            if ((i + 1) % 30 == 0 || i + 1 == camera.size()) {
                std::cout << "\rFrame " << (i + 1) << '/' << camera.size();
                if (UsesImu(args.sensor)) {
                    std::cout << " | IMU batch " << imu_batch.size();
                }
                std::cout << " | track " << std::fixed << std::setprecision(1)
                          << (track_s * 1000.0) << " ms" << std::flush;
            }

            if (args.realtime && i + 1 < camera.size()) {
                const double frame_period_s =
                    static_cast<double>(camera[i + 1].timestamp_ns -
                                        camera[i].timestamp_ns) * 1e-9;
                if (track_s < frame_period_s) {
                    std::this_thread::sleep_for(
                        std::chrono::duration<double>(frame_period_s - track_s));
                }
            }
        }
        std::cout << '\n';

        slam.Shutdown();
        if (remoteViewer) {
            remoteViewer->stop();
        }
        // No observation arrives after shutdown; drain what is queued.
        if (objectTracking) {
            objectTracking->stop();
            std::cout << project_object::DescribeStatistics(objectTracking->statistics()) << '\n';
        }
        // Preserve the live runner's sparse map export on completion or Ctrl+C.
        // Export every valid Atlas map before the empty-current-map guard below.
        slam.SavePointCloudPLY(joinPath(args.output_dir, "ORB_SLAM3_PointCloud"));
        statistics.flush();
        if (!statistics) throw std::runtime_error("Failed writing tracking.csv");

        if (args.sensor == SENSOR_MONO) {
            // ORB-SLAM3's monocular examples conventionally save keyframes.
            const std::string keyframePath = joinPath(args.output_dir, "KeyFrameTrajectory.txt");
            slam.SaveKeyFrameTrajectoryTUM(keyframePath);

            // Also save every tracked frame of the largest map, for
            // frame-level analysis. The EuRoC exporter accepts monocular
            // input: timestamps are SLAM seconds * 1e9, poses are Twc relative
            // to that map's first keyframe, and the scale is arbitrary.
            // It must not run when no map has keyframes (see below).
            std::ifstream keyframes(keyframePath);
            if (keyframes.peek() != std::ifstream::traits_type::eof()) {
                slam.SaveTrajectoryEuRoC(joinPath(args.output_dir, "CameraTrajectory.txt"));
            } else {
                std::cerr << "The final map has no keyframes; skipping CameraTrajectory.txt.\n";
            }
        } else {
            // The upstream EuRoC exporters dereference an uninitialized map
            // pointer if no map retains keyframes. Use the safe current-map
            // TUM exporter to check availability without changing core code.
            const std::string preview = joinPath(args.output_dir, "CurrentMapKeyFramesTUM.txt");
            slam.SaveKeyFrameTrajectoryTUM(preview);
            std::ifstream keyframes(preview);
            if (keyframes.peek() == std::ifstream::traits_type::eof()) {
                std::cerr << "Replay processed " << processed << " frames, but the final map has no keyframes. "
                          << "Skipping trajectory export; tracking was not validated.\n";
                return 2;
            }
            if (args.sensor == SENSOR_RGBD) {
                slam.SaveTrajectoryTUM(joinPath(args.output_dir, "CameraTrajectory.txt"));
                slam.SaveKeyFrameTrajectoryTUM(joinPath(args.output_dir, "KeyFrameTrajectory.txt"));
            } else {
                // Monocular-inertial, stereo and stereo-inertial. For the
                // inertial modes upstream writes IMU-body poses (Twb), not
                // camera poses; stereo-only writes left-camera poses.
                slam.SaveTrajectoryEuRoC(joinPath(args.output_dir, "CameraTrajectory.txt"));
                slam.SaveKeyFrameTrajectoryEuRoC(joinPath(args.output_dir, "KeyFrameTrajectory.txt"));
            }
        }

        std::cout << "Finished. Mean frame processing time: "
                  << std::fixed << std::setprecision(2)
                  << (1000.0 * total_track_s / static_cast<double>(std::max(std::size_t(1), processed)))
                  << " ms\nSaved trajectories under: " << args.output_dir << '\n';

        return EXIT_SUCCESS;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << '\n';
        return EXIT_FAILURE;
    }
}
