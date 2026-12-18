#include "LiveConfig.h"

#include <cstdlib>
#include <sstream>
#include <stdexcept>

namespace {
LiveSensorMode parseSensorMode(const std::string& s) {
    if (s == "mono") return LiveSensorMode::MONO;
    if (s == "mono-imu") return LiveSensorMode::MONO_IMU;
    if (s == "stereo") return LiveSensorMode::STEREO;
    if (s == "stereo-imu") return LiveSensorMode::STEREO_IMU;
    if (s == "rgbd") return LiveSensorMode::RGBD;
    throw std::runtime_error("Unknown sensor mode: " + s);
}

int parsePositiveInt(const std::string& text, const std::string& option) {
    const int value = std::atoi(text.c_str());
    if (value <= 0) {
        throw std::runtime_error(option + " requires a positive integer");
    }
    return value;
}
}

std::string LiveUsage() {
    std::ostringstream os;
    os
        << "Usage:\n"
        << "  live_runner --source rtsp --rtsp URL --sensor mono [actions/options]\n\n"
        << "Actions (enable at least one):\n"
        << "  --slam                     Run ORB-SLAM3\n"
        << "  --record DIR               Record the incoming sensor stream\n\n"
        << "SLAM options:\n"
        << "  --vocab FILE               ORB vocabulary (required with --slam)\n"
        << "  --settings FILE            ORB-SLAM3 settings (required with --slam)\n"
        << "  --viewer / --no-viewer     Enable/disable Pangolin viewer\n"
        << "  --output-dir DIR           SLAM outputs (default: external experiment_results/live_results)\n\n"
        << "Input options:\n"
        << "  --source rtsp              Current implemented source\n"
        << "  --rtsp URL                 RTSP camera URL\n"
        << "  --sensor MODE              mono | mono-imu | stereo | stereo-imu | rgbd\n"
        << "  --width N                  Expected camera width (default: 1280)\n"
        << "  --height N                 Expected camera height (default: 720)\n"
        << "  --imu-port N               SensorLog UDP port (default: 5555)\n"
        << "  --imu-timeout-ms N         Max wait for IMU coverage (default: 500)\n"
        << "  --camera-time-offset-ms X  Constant camera timing correction in ms\n\n"
        << "Current RTSP modes:\n"
        << "  mono      : camera only (OpenCV/GStreamer frontend)\n"
        << "  mono-imu  : native GStreamer appsink camera + SensorLog UDP IMU\n"
        << "              Camera cadence is taken from GstBuffer PTS; host arrival\n"
        << "              timestamps are recorded only as diagnostics.\n"
        << "  stereo / stereo-imu / rgbd still need acquisition backends.\n";
    os << "\nFeature filtering (mono/mono-IMU SLAM only):\n"
       << project_filtering::FilterUsage();
    os << "\nObject tracking (with --async-semantics):\n"
       << project_object::ObjectTrackingUsage();
    os << "\nRemote viewer (with --slam; replaces --viewer):\n"
       << project_remote_viewer::RemoteViewerUsage();
    return os.str();
}

LiveConfig ParseLiveConfig(int argc, char** argv) {
    LiveConfig cfg;
    const char* resultsRoot = std::getenv("SLAM_RESULTS_ROOT");
    cfg.output_dir = std::string(resultsRoot ? resultsRoot : ORB_PROJECT_RESULTS_ROOT) + "/live_results";

    for (int i = 1; i < argc; ++i) {
        if (cfg.objects.consumeArgument(argc, argv, i)) {
            continue;
        }
        if (cfg.remote.consumeArgument(argc, argv, i)) {
            continue;
        }
        if (cfg.filter.consumeArgument(argc, argv, i)) {
            continue;
        }
        const std::string arg = argv[i];

        if (arg == "--help" || arg == "-h") {
            throw std::runtime_error(LiveUsage());
        } else if (arg == "--source") {
            if (++i >= argc) throw std::runtime_error("--source requires a value");
            cfg.source = argv[i];
        } else if (arg == "--rtsp") {
            if (++i >= argc) throw std::runtime_error("--rtsp requires a URL");
            cfg.rtsp_url = argv[i];
        } else if (arg == "--sensor") {
            if (++i >= argc) throw std::runtime_error("--sensor requires a mode");
            cfg.sensor = parseSensorMode(argv[i]);
        } else if (arg == "--slam") {
            cfg.run_slam = true;
        } else if (arg == "--record") {
            if (++i >= argc) throw std::runtime_error("--record requires a directory");
            cfg.record = true;
            cfg.dataset_dir = argv[i];
        } else if (arg == "--vocab") {
            if (++i >= argc) throw std::runtime_error("--vocab requires a file");
            cfg.vocabulary_path = argv[i];
        } else if (arg == "--settings") {
            if (++i >= argc) throw std::runtime_error("--settings requires a file");
            cfg.settings_path = argv[i];
        } else if (arg == "--viewer") {
            cfg.viewer = true;
        } else if (arg == "--no-viewer") {
            cfg.viewer = false;
        } else if (arg == "--output-dir") {
            if (++i >= argc) throw std::runtime_error("--output-dir requires a directory");
            cfg.output_dir = argv[i];
        } else if (arg == "--width") {
            if (++i >= argc) throw std::runtime_error("--width requires an integer");
            cfg.expected_width = parsePositiveInt(argv[i], "--width");
        } else if (arg == "--height") {
            if (++i >= argc) throw std::runtime_error("--height requires an integer");
            cfg.expected_height = parsePositiveInt(argv[i], "--height");
        } else if (arg == "--imu-port") {
            if (++i >= argc) throw std::runtime_error("--imu-port requires an integer");
            cfg.imu_port = parsePositiveInt(argv[i], "--imu-port");
        } else if (arg == "--imu-timeout-ms") {
            if (++i >= argc) throw std::runtime_error("--imu-timeout-ms requires an integer");
            cfg.imu_timeout_ms = parsePositiveInt(argv[i], "--imu-timeout-ms");
        } else if (arg == "--camera-time-offset-ms") {
            if (++i >= argc) throw std::runtime_error("--camera-time-offset-ms requires a number");
            cfg.camera_time_offset_ms = std::atof(argv[i]);
        } else {
            throw std::runtime_error("Unknown argument: " + arg + "\n\n" + LiveUsage());
        }
    }

    if (!cfg.run_slam && !cfg.record) {
        throw std::runtime_error(
            "Nothing to do: enable --slam and/or --record DIR\n\n" + LiveUsage());
    }

    if (cfg.source != "rtsp") {
        throw std::runtime_error("Unsupported source: " + cfg.source);
    }

    if (cfg.rtsp_url.empty()) {
        throw std::runtime_error("--rtsp URL is required for --source rtsp");
    }

    if (cfg.run_slam) {
        if (cfg.vocabulary_path.empty()) {
            throw std::runtime_error("--vocab FILE is required with --slam");
        }
        if (cfg.settings_path.empty()) {
            throw std::runtime_error("--settings FILE is required with --slam");
        }
    }

    cfg.filter.validate();
    cfg.objects.validate(cfg.filter.asyncSemantics, cfg.sensor == LiveSensorMode::RGBD);
    cfg.remote.validate();
    if (cfg.remote.enabled) {
        if (!cfg.run_slam) {
            throw std::runtime_error("--remote-viewer requires --slam");
        }
        // The browser takes the place of the local Pangolin and OpenCV windows.
        cfg.viewer = false;
    }
    if (cfg.filter.enabled() && (!cfg.run_slam ||
        (cfg.sensor != LiveSensorMode::MONO && cfg.sensor != LiveSensorMode::MONO_IMU))) {
        throw std::runtime_error("Feature filtering requires mono/mono-IMU --slam");
    }
    return cfg;
}
