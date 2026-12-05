#include "project/filtering/FilterConfig.h"
#include "project/filtering/MaskCache.h"

#include <opencv2/imgcodecs.hpp>

#include <sys/stat.h>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace {

volatile std::sig_atomic_t running = 1;

void Stop(int) { running = 0; }

struct ImageRecord {
    std::string key;
    std::string timestamp;
};

std::string AbsoluteExistingPath(const std::string& path) {
    char* resolved = realpath(path.c_str(), nullptr);
    if (!resolved) {
        throw std::runtime_error("Cannot resolve input path: " + path);
    }
    std::string result(resolved);
    std::free(resolved);
    return result;
}

void MakeDirectories(const std::string& path) {
    if (path.empty()) {
        return;
    }
    struct stat info;
    if (stat(path.c_str(), &info) == 0) {
        if (!S_ISDIR(info.st_mode)) {
            throw std::runtime_error("Expected directory: " + path);
        }
        return;
    }
    const size_t slash = path.find_last_of('/');
    if (slash != std::string::npos) {
        MakeDirectories(path.substr(0, slash));
    }
    if (mkdir(path.c_str(), 0755) != 0 && errno != EEXIST) {
        throw std::runtime_error("Cannot create directory: " + path);
    }
}

std::vector<ImageRecord> ReadImages(const std::string& source) {
    std::vector<ImageRecord> records;
    std::ifstream camera(source + "/camera.csv");
    if (camera) {
        std::string line;
        if (!std::getline(camera, line) || line.find("timestamp_ns,filename") != 0) {
            throw std::runtime_error("Expected camera.csv header timestamp_ns,filename");
        }
        while (std::getline(camera, line)) {
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            std::stringstream row(line);
            std::string timestamp;
            std::string key;
            if (!std::getline(row, timestamp, ',') || !std::getline(row, key, ',')) {
                throw std::runtime_error("Malformed camera.csv row");
            }
            size_t consumed = 0;
            if (std::stoll(timestamp, &consumed) < 0 || consumed != timestamp.size()) {
                throw std::runtime_error("Invalid camera source timestamp");
            }
            records.push_back({key, timestamp});
        }
    } else {
        std::vector<cv::String> paths;
        cv::glob(source + "/*.png", paths);
        for (const auto& path : paths) {
            records.push_back({path.substr(path.find_last_of('/') + 1), ""});
        }
    }
    if (records.empty()) {
        throw std::runtime_error("No camera.csv records or PNG images");
    }
    std::set<std::string> keys;
    for (const auto& record : records) {
        project_filtering::RequireSafeImageKey(record.key);
        if (!keys.insert(record.key).second) {
            throw std::runtime_error("Repeated image key: " + record.key);
        }
    }
    return records;
}

std::string Usage() {
    return "Usage: generate_semantic_masks SOURCE --output NEW_DIR --semantic-model MODEL.onnx [options]\n"
           "SOURCE is a converted dataset with camera.csv, or a directory of PNG images.\n" +
           project_filtering::FilterUsage();
}

}  // namespace

int main(int argc, char** argv) {
    try {
        project_filtering::FilterConfig config;
        std::string source;
        std::string output;
        for (int i = 1; i < argc; ++i) {
            const std::string argument = argv[i];
            if (argument == "--help" || argument == "-h") {
                std::cout << Usage();
                return 0;
            }
            if (config.consumeArgument(argc, argv, i)) {
                continue;
            }
            if (argument == "--output") {
                if (++i >= argc) {
                    throw std::invalid_argument("--output requires a new directory");
                }
                output = argv[i];
            } else if (source.empty() && !argument.empty() && argument.front() != '-') {
                source = argument;
            } else {
                throw std::invalid_argument("Unknown argument: " + argument);
            }
        }
        config.validate();
        if (source.empty() || output.empty() || config.model.empty() ||
            !config.maskCache.empty() || config.observeOnly || config.asyncSemantics) {
            throw std::invalid_argument(Usage());
        }
        source = AbsoluteExistingPath(source);
        config.model = AbsoluteExistingPath(config.model);
        const auto records = ReadImages(source);
        auto filter = config.create();
        const size_t slash = output.find_last_of('/');
        if (slash != std::string::npos) {
            MakeDirectories(output.substr(0, slash));
        }
        // Atomic directory creation refuses overwrites, including partial caches.
        if (mkdir(output.c_str(), 0755) != 0) {
            throw std::runtime_error("Output must be a new directory: " + output);
        }
        output = AbsoluteExistingPath(output);
        std::ofstream index(output + "/index.csv");
        if (!index) {
            throw std::runtime_error("Cannot create mask index");
        }
        index << "image_key,timestamp_ns,width,height,bgr_sha256\n";
        std::signal(SIGINT, Stop);
        std::signal(SIGTERM, Stop);
        const auto start = std::chrono::steady_clock::now();
        for (size_t i = 0; i < records.size(); ++i) {
            if (!running) {
                std::cerr << "Interrupted; partial cache has no completion marker.\n";
                return 130;
            }
            const auto& record = records[i];
            cv::Mat image = cv::imread(source + "/" + record.key, cv::IMREAD_COLOR);
            if (image.empty()) {
                throw std::runtime_error("Cannot read image: " + record.key);
            }
            const int64_t timestamp = record.timestamp.empty() ? 0 : std::stoll(record.timestamp);
            auto result = filter->process({image, record.key, timestamp});
            project_filtering::ValidateMask(result.exclusionMask, image.size());
            const std::string target = output + "/" + record.key + ".mask.png";
            MakeDirectories(target.substr(0, target.find_last_of('/')));
            if (!cv::imwrite(target, result.exclusionMask)) {
                throw std::runtime_error("Cannot save mask: " + target);
            }
            index << record.key << ',' << record.timestamp << ',' << image.cols << ',' << image.rows
                  << ',' << project_filtering::BgrSha256(image) << '\n';
            if (i % 30 == 0 || i + 1 == records.size()) {
                std::cout << "Masks: " << i + 1 << '/' << records.size() << '\n';
            }
        }
        index.close();
        if (!index) {
            throw std::runtime_error("Failed writing mask index");
        }
        // Same schema as Python-generated caches; written only after success.
        config.writeMetadata(output + "/filter.json", records.size(), source);
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::cout << "Generated " << records.size() << " masks in " << seconds
                  << " s (" << records.size() / seconds << " frames/s).\nOutput: " << output << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "ERROR: " << error.what() << '\n';
        return 1;
    }
}
