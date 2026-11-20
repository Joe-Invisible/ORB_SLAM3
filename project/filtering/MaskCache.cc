#include "MaskCache.h"

#include <openssl/evp.h>

#include <array>
#include <fstream>
#include <iomanip>
#include <memory>
#include <sstream>
#include <stdexcept>

namespace project_filtering {
namespace {

class Sha256 {
public:
    Sha256() : context_(EVP_MD_CTX_new(), EVP_MD_CTX_free) {
        if (!context_ || EVP_DigestInit_ex(context_.get(), EVP_sha256(), nullptr) != 1) {
            throw std::runtime_error("Cannot initialize SHA256");
        }
    }

    void update(const void* bytes, size_t size) {
        if (EVP_DigestUpdate(context_.get(), bytes, size) != 1) {
            throw std::runtime_error("Cannot update SHA256");
        }
    }

    std::string finish() {
        std::array<unsigned char, EVP_MAX_MD_SIZE> digest;
        unsigned int length = 0;
        if (EVP_DigestFinal_ex(context_.get(), digest.data(), &length) != 1) {
            throw std::runtime_error("Cannot finalize SHA256");
        }
        std::ostringstream text;
        text << std::hex << std::setfill('0');
        for (unsigned int i = 0; i < length; ++i) {
            text << std::setw(2) << static_cast<unsigned int>(digest[i]);
        }
        return text.str();
    }

private:
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> context_;
};

}  // namespace

void RequireSafeImageKey(const std::string& key) {
    if (key.empty() || key.front() == '/' || key.find("..") != std::string::npos ||
        key.find_first_of(",\"\r\n\\") != std::string::npos) {
        throw std::invalid_argument("Require a safe source-relative image key: " + key);
    }
}

std::string BgrSha256(const cv::Mat& image) {
    if (image.empty() || image.type() != CV_8UC3) {
        throw std::invalid_argument("Mask cache requires BGR8 source pixels");
    }
    Sha256 hash;
    for (int row = 0; row < image.rows; ++row) {
        hash.update(image.ptr(row), image.cols * image.elemSize());
    }
    return hash.finish();
}

std::string FileSha256(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("Cannot hash file: " + path);
    }
    Sha256 hash;
    std::array<char, 65536> buffer;
    while (input.read(buffer.data(), buffer.size()) || input.gcount()) {
        hash.update(buffer.data(), input.gcount());
    }
    if (!input.eof()) {
        throw std::runtime_error("Error reading file: " + path);
    }
    return hash.finish();
}

}  // namespace project_filtering
