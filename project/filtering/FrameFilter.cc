#include "FrameFilter.h"
#include "MaskCache.h"

#include <opencv2/imgcodecs.hpp>

#include <fstream>
#include <sstream>
#include <utility>

namespace project_filtering {

CachedMaskFilter::CachedMaskFilter(std::string root) : root_(std::move(root)) {
    cv::FileStorage metadata(root_ + "/filter.json",
                             cv::FileStorage::READ | cv::FileStorage::FORMAT_JSON);
    if (!metadata.isOpened() || int(metadata["complete"]) != 1 || int(metadata["schema"]) != 1) {
        throw std::runtime_error("Incomplete or unsupported mask cache");
    }
    std::ifstream index(root_ + "/index.csv");
    std::string line;
    std::getline(index, line);
    if (!line.empty() && line.back() == '\r') {
        line.pop_back();
    }
    if (line != "image_key,timestamp_ns,width,height,bgr_sha256") {
        throw std::runtime_error("Invalid mask index");
    }
    while (std::getline(index, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        std::stringstream stream(line);
        std::vector<std::string> fields;
        std::string item;
        while (std::getline(stream, item, ',')) {
            fields.push_back(item);
        }
        if (fields.size() != 5 || entries_.count(fields[0])) {
            throw std::runtime_error("Malformed or repeated mask index row");
        }
        RequireSafeImageKey(fields[0]);
        entries_[fields[0]] = {fields[1], fields[4], std::stoi(fields[2]), std::stoi(fields[3])};
    }
    if (entries_.empty() || entries_.size() != static_cast<size_t>(int(metadata["images"]))) {
        throw std::runtime_error("Incomplete mask index");
    }
}

FilterResult CachedMaskFilter::process(const FrameContext& frame) {
    RequireSafeImageKey(frame.imageKey);
    auto found = entries_.find(frame.imageKey);
    if (found == entries_.end()) {
        throw std::runtime_error("Image absent from mask index: " + frame.imageKey);
    }
    const Entry& entry = found->second;
    if ((!entry.timestamp.empty() && std::stoll(entry.timestamp) != frame.sourceTimestampNs) ||
        entry.width != frame.image.cols || entry.height != frame.image.rows ||
        frame.image.type() != CV_8UC3) {
        throw std::runtime_error("Mask identity/time/geometry mismatch: " + frame.imageKey);
    }
    if (BgrSha256(frame.image) != entry.hash) {
        throw std::runtime_error("Mask source pixels changed: " + frame.imageKey);
    }
    cv::Mat mask = cv::imread(root_ + "/" + frame.imageKey + ".mask.png", cv::IMREAD_UNCHANGED);
    if (mask.empty()) {
        throw std::runtime_error("Missing mask for image: " + frame.imageKey);
    }
    ValidateMask(mask, frame.image.size());
    return {mask};
}

}  // namespace project_filtering
