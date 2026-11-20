#pragma once

#include <opencv2/core.hpp>

#include <string>

namespace project_filtering {

void RequireSafeImageKey(const std::string& key);
std::string BgrSha256(const cv::Mat& image);
std::string FileSha256(const std::string& path);

}  // namespace project_filtering
