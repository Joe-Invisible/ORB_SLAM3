#include "FilterConfig.h"
#include "MaskCache.h"
#include "YoloPostprocess.h"

#include <sstream>
#include <stdexcept>

namespace project_filtering {
namespace {

int ParseInteger(const std::string& text) {
    size_t consumed = 0;
    int value = std::stoi(text, &consumed);
    if (consumed != text.size()) {
        throw std::invalid_argument("Expected integer: " + text);
    }
    return value;
}

float ParseFloat(const std::string& text) {
    size_t consumed = 0;
    float value = std::stof(text, &consumed);
    if (consumed != text.size()) {
        throw std::invalid_argument("Expected number: " + text);
    }
    return value;
}

}  // namespace

bool FilterConfig::consumeArgument(int argc, char** argv, int& index) {
    const std::string option = argv[index];
    if (option == "--async-semantics") {
        asyncSemantics = true;
        return true;
    }
    if (option == "--observe-masks") {
        observeOnly = true;
        return true;
    }
    if (option != "--mask-cache" && option != "--semantic-model" &&
        option != "--filter-classes" && option != "--filter-confidence" &&
        option != "--filter-iou" && option != "--filter-dilate" && option != "--filter-threads") {
        return false;
    }
    if (++index >= argc) {
        throw std::invalid_argument(option + " requires a value");
    }
    const std::string value = argv[index];
    if (option == "--mask-cache") {
        maskCache = value;
    } else if (option == "--semantic-model") {
        model = value;
    } else {
        hasInferenceOptions = true;
        if (option == "--filter-classes") {
            yolo.classes.clear();
            if (value.empty() || value.back() == ',') {
                throw std::invalid_argument("Require comma-separated class IDs");
            }
            std::stringstream stream(value);
            std::string item;
            while (std::getline(stream, item, ',')) {
                yolo.classes.push_back(ParseInteger(item));
            }
        } else if (option == "--filter-confidence") {
            yolo.confidence = ParseFloat(value);
        } else if (option == "--filter-iou") {
            yolo.nmsIou = ParseFloat(value);
        } else if (option == "--filter-dilate") {
            yolo.dilationPixels = ParseInteger(value);
        } else if (option == "--filter-threads") {
            yolo.threads = ParseInteger(value);
        }
    }
    return true;
}

bool FilterConfig::enabled() const {
    return !maskCache.empty() || !model.empty();
}

void FilterConfig::validate() const {
    detail::ValidateYoloOptions(yolo);
    if (!maskCache.empty() && !model.empty()) {
        throw std::invalid_argument("Select --mask-cache or --semantic-model, not both");
    }
    if (observeOnly && !enabled()) {
        throw std::invalid_argument("--observe-masks requires a mask provider");
    }
    if (asyncSemantics && (model.empty() || observeOnly)) {
        throw std::invalid_argument("--async-semantics requires --semantic-model and excludes --observe-masks");
    }
    if (hasInferenceOptions && model.empty()) {
        throw std::invalid_argument("--filter-* options require --semantic-model; cached policy is already fixed");
    }
}

std::unique_ptr<FrameFilter> FilterConfig::create() const {
    validate();
    if (!maskCache.empty()) {
        return std::unique_ptr<FrameFilter>(new CachedMaskFilter(maskCache));
    }
    if (!model.empty()) {
#ifdef ORB_HAVE_ONNX_FILTER
        return std::unique_ptr<FrameFilter>(new YoloSegmentationFilter(model, yolo));
#else
        throw std::runtime_error("Native segmentation was disabled at build time; configure ORB_ENABLE_ONNX_FILTER=ON and ONNXRUNTIME_ROOT");
#endif
    }
    return nullptr;
}

void FilterConfig::writeMetadata(const std::string& path, int imageCount,
                                 const std::string& source) const {
    cv::FileStorage output(path, cv::FileStorage::WRITE | cv::FileStorage::FORMAT_JSON);
    if (!output.isOpened()) {
        throw std::runtime_error("Cannot write filter metadata: " + path);
    }
    output << "schema" << 1 << "complete" << 1;
    if (imageCount >= 0) {
        output << "images" << imageCount << "source" << source;
    }
    output << "convention" << "0=eligible,255=excluded"
           << "coordinates" << "original distorted BGR image"
           << "mode" << (asyncSemantics ? "async-frames" : (observeOnly ? "observe" : "reject"));
    if (asyncSemantics) {
        output << "queue" << "every frame; FIFO; one in flight; at most 3 waiting; "
                             "overload drops the oldest waiting non-keyframe"
               << "result_expiry" << "map validity"
               << "masked_likelihood_ratio" << 4.0
               << "background_likelihood_ratio" << (1.0 / 1.5)
               << "minimum_masked_keyframes" << 2
               << "minimum_observed_keyframes" << 2
               << "dynamic_threshold" << 0.8 << "static_threshold" << 0.35;
    }
    if (!maskCache.empty()) {
        output << "backend" << "cached" << "cache" << maskCache
               << "cache_metadata_sha256" << FileSha256(maskCache + "/filter.json");
    } else if (!model.empty()) {
        output << "backend" << "onnxruntime-cpu" << "model" << model
               << "model_sha256" << FileSha256(model) << "classes" << yolo.classes
               << "confidence" << yolo.confidence << "nms_iou" << yolo.nmsIou
               << "dilation_pixels" << yolo.dilationPixels
               << "max_detections" << yolo.maxDetections << "threads" << yolo.threads
               << "preprocessing" << "centered square/static letterbox, BGR to RGB, FP32 /255"
               << "mask_processing" << "retina: unpad logits, bilinear resize, threshold >0, box crop, union, dilation";
#ifdef ORB_HAVE_ONNX_FILTER
        output << "runtime_version" << YoloSegmentationFilter::runtimeVersion();
#endif
    }
}

std::string FilterUsage() {
    return
        "  --mask-cache DIR           Use frame-bound cached masks\n"
        "  --semantic-model FILE      Run native CPU ONNX segmentation per frame\n"
        "  --async-semantics          Segment every frame in the background; apply to keyframes\n"
        "  --observe-masks            Classify features without rejection\n"
        "  --filter-classes 0,2       COCO class IDs (default: 0/person)\n"
        "  --filter-confidence X      Confidence threshold (default: 0.20)\n"
        "  --filter-iou X             Class-aware NMS IoU (default: 0.70)\n"
        "  --filter-dilate N          Mask dilation radius in original pixels (default: 2)\n"
        "  --filter-threads N         ONNX Runtime CPU threads (default: 2)\n";
}

}  // namespace project_filtering
