#include "YoloSegmentationFilter.h"
#include "YoloPostprocess.h"

#include <onnxruntime_cxx_api.h>
#include <opencv2/dnn.hpp>

#include <array>
#include <stdexcept>

namespace project_filtering {

class YoloSegmentationFilter::Impl {
public:
    Impl(const std::string& modelPath, const YoloFilterOptions& config)
        : options(config), environment(ORT_LOGGING_LEVEL_WARNING, "orb-semantic-filter") {
        detail::ValidateYoloOptions(options);
        Ort::SessionOptions sessionOptions;
        sessionOptions.SetIntraOpNumThreads(options.threads);
        sessionOptions.SetInterOpNumThreads(1);
        sessionOptions.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        session.reset(new Ort::Session(environment, modelPath.c_str(), sessionOptions));

        if (session->GetInputCount() != 1 || session->GetOutputCount() != 2) {
            throw std::invalid_argument("Require a raw YOLO segmentation export with one input and two outputs");
        }
        Ort::AllocatorWithDefaultOptions allocator;
        inputName = session->GetInputNameAllocated(0, allocator).get();
        inputShape = session->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        if (session->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            inputShape.size() != 4 || inputShape[0] != 1 || inputShape[1] != 3 ||
            inputShape[2] <= 0 || inputShape[3] <= 0 || inputShape[2] > 8192 || inputShape[3] > 8192) {
            throw std::invalid_argument("Require static FP32 [1,3,H,W] input; export with dynamic=False, half=False");
        }
        inputSize = cv::Size(inputShape[3], inputShape[2]);
        for (size_t i = 0; i < 2; ++i) {
            outputNames[i] = session->GetOutputNameAllocated(i, allocator).get();
            outputShapes[i] = session->GetOutputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape();
            if (session->GetOutputTypeInfo(i).GetTensorTypeAndShapeInfo().GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
                throw std::invalid_argument("Require FP32 YOLO outputs");
            }
        }
        predictionIndex = outputShapes[0].size() == 3 ? 0 : 1;
        prototypeIndex = 1 - predictionIndex;
        const auto& predictions = outputShapes[predictionIndex];
        const auto& prototypes = outputShapes[prototypeIndex];
        if (predictions.size() != 3 || prototypes.size() != 4 || predictions[0] != 1 || prototypes[0] != 1) {
            throw std::invalid_argument("Unsupported YOLO output layout; export with nms=False");
        }
        for (const auto& shape : outputShapes) {
            for (int64_t dimension : shape) {
                if (dimension <= 0 || dimension > 1000000) {
                    throw std::invalid_argument("Require static positive YOLO output dimensions");
                }
            }
        }
        // Raw YOLOv8/11 heads emit anchors on the stride-8/16/32 grids.
        // NMS/end-to-end exports also have rank-3 outputs, but use an NxD
        // detection layout. Reject them instead of mistaking N for channels.
        int64_t expectedAnchors = 0;
        for (int stride : {8, 16, 32}) {
            expectedAnchors += (inputShape[2] / stride) * (inputShape[3] / stride);
        }
        if (inputShape[2] % 32 || inputShape[3] % 32 || predictions[2] != expectedAnchors ||
            prototypes[2] != inputShape[2] / 4 || prototypes[3] != inputShape[3] / 4) {
            throw std::invalid_argument("Require raw YOLOv8/11 heads; export with nms=False at stride-32 input dimensions");
        }
        const int64_t classes = predictions[1] - 4 - prototypes[1];
        for (int classId : options.classes) {
            if (classId >= classes) {
                throw std::invalid_argument("Class ID absent from model, or incompatible segmentation layout");
            }
        }
        auto metadata = session->GetModelMetadata();
        auto task = metadata.LookupCustomMetadataMapAllocated("task", allocator);
        if (!task || std::string(task.get()) != "segment") {
            throw std::invalid_argument("Require Ultralytics metadata task=segment");
        }
    }

    FilterResult process(const FrameContext& frame) {
        cv::Mat padded = detail::LetterboxBgr(frame.image, inputSize);
        // BGR -> RGB, HWC -> NCHW, uint8 -> FP32 in [0,1].
        cv::Mat blob = cv::dnn::blobFromImage(padded, 1.0 / 255.0, inputSize,
                                             cv::Scalar(), true, false, CV_32F);
        auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        auto tensor = Ort::Value::CreateTensor<float>(memory, blob.ptr<float>(), blob.total(),
                                                     inputShape.data(), inputShape.size());
        const char* inputNames[] = {inputName.c_str()};
        const char* names[] = {outputNames[0].c_str(), outputNames[1].c_str()};
        auto outputs = session->Run(Ort::RunOptions{nullptr}, inputNames, &tensor, 1, names, 2);
        for (size_t i = 0; i < outputs.size(); ++i) {
            if (!outputs[i].IsTensor() || outputs[i].GetTensorTypeAndShapeInfo().GetShape() != outputShapes[i]) {
                throw std::runtime_error("YOLO runtime output shape changed");
            }
        }
        const auto& p = outputShapes[predictionIndex];
        const auto& m = outputShapes[prototypeIndex];
        cv::Mat predictions(p[1], p[2], CV_32F, outputs[predictionIndex].GetTensorMutableData<float>());
        cv::Mat prototypes(m[1], m[2] * m[3], CV_32F, outputs[prototypeIndex].GetTensorMutableData<float>());
        return {detail::DecodeYoloMask(predictions, prototypes, cv::Size(m[3], m[2]),
                                       inputSize, frame.image.size(), options)};
    }

    YoloFilterOptions options;
    Ort::Env environment;
    std::unique_ptr<Ort::Session> session;
    std::string inputName;
    std::vector<int64_t> inputShape;
    std::array<std::string, 2> outputNames;
    std::array<std::vector<int64_t>, 2> outputShapes;
    cv::Size inputSize;
    size_t predictionIndex = 0;
    size_t prototypeIndex = 1;
};

YoloSegmentationFilter::YoloSegmentationFilter(const std::string& modelPath,
                                             const YoloFilterOptions& options)
    : impl_(new Impl(modelPath, options)) {}

YoloSegmentationFilter::~YoloSegmentationFilter() = default;

FilterResult YoloSegmentationFilter::process(const FrameContext& frame) {
    return impl_->process(frame);
}

cv::Size YoloSegmentationFilter::inputSize() const { return impl_->inputSize; }
const YoloFilterOptions& YoloSegmentationFilter::options() const { return impl_->options; }
std::string YoloSegmentationFilter::runtimeVersion() { return Ort::GetVersionString(); }

}  // namespace project_filtering
