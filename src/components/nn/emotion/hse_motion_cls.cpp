#include "emotion/hse_motion_cls.hpp"

#include <algorithm>
#include <cmath>

#include "utils/tdl_log.hpp"

namespace {

// AffectNet 8 类 -> SDK 现有 7 类
constexpr int kHseClasses = 8;
constexpr int kSdkClasses = 7;

// logits 域的合并：logsumexp(a, b) 等价于概率域 p_a + p_b
inline float log_plus(float a, float b) {
  const float hi = std::max(a, b);
  const float lo = std::min(a, b);
  if (hi <= -3.0e38f) {
    return hi;
  }
  return hi + std::log1p(std::exp(lo - hi));
}

// 0 anger, 1 contempt, 2 disgust, 3 fear, 4 happy, 5 neutral, 6 sad, 7 surprise
inline void mergeToSdkClasses(const float* src, std::vector<float>& dst) {
  dst.resize(kSdkClasses);
  dst[0] = src[0];                    // anger
  dst[1] = log_plus(src[1], src[2]);  // disgust <- contempt + disgust
  dst[2] = src[3];                    // fear
  dst[3] = src[4];                    // happy
  dst[4] = src[5];                    // neutral
  dst[5] = src[6];                    // sad
  dst[6] = src[7];                    // surprise
}

}  // namespace

HSEmotion_CLS::HSEmotion_CLS() : BaseModel() {
  // ImageNet 归一化已在转换时写入模型，这里必须保持恒等变换
  net_param_.model_config.rgb_order = "rgb";
  net_param_.model_config.mean = {0.0f, 0.0f, 0.0f};
  net_param_.model_config.std = {1.0f, 1.0f, 1.0f};
  keep_aspect_ratio_ = false;
  // 注意：这里不预设预处理器，在 onModelOpened 里按输入类型决定
}

HSEmotion_CLS::~HSEmotion_CLS() {}

int32_t HSEmotion_CLS::onModelOpened() {
  const auto& output_names = net_->getOutputNames();
  if (output_names.size() != 1) {
    LOGE("HSEmotion expects exactly 1 output, got %zu", output_names.size());
    return -1;
  }
  output_name_ = output_names[0];

  TensorInfo info = net_->getTensorInfo(output_name_);
  if (info.tensor_elem != kHseClasses) {
    LOGE("HSEmotion expects %d classes, got %d", kHseClasses, info.tensor_elem);
    return -1;
  }
  // 注意：CV181X 默认编译带 -DDISABLE_LOG，LOGI 会被编译掉，用 LOGIP 才能打印
  LOGIP("HSEmotion output:%s, classes:%d, dtype:%d", output_name_.c_str(),
        info.tensor_elem, static_cast<int>(info.data_type));

  const auto& input_names = net_->getInputNames();
  if (!input_names.empty()) {
    TensorInfo in_info = net_->getTensorInfo(input_names[0]);
    LOGIP("HSEmotion input:%s, dtype:%d, shape:%d,%d,%d,%d",
          input_names[0].c_str(), static_cast<int>(in_info.data_type),
          in_info.shape[0], in_info.shape[1], in_info.shape[2],
          in_info.shape[3]);
  }
  return 0;
}

int32_t HSEmotion_CLS::outputParse(
    const std::vector<std::shared_ptr<BaseImage>>& images,
    std::vector<std::shared_ptr<ModelOutputInfo>>& out_datas) {
  if (output_name_.empty()) {
    output_name_ = net_->getOutputNames()[0];
  }
  TensorInfo info = net_->getTensorInfo(output_name_);
  std::shared_ptr<BaseTensor> tensor = net_->getOutputTensor(output_name_);
  if (tensor == nullptr) {
    LOGE("HSEmotion output tensor %s not found", output_name_.c_str());
    return -1;
  }

  const int num_classes = info.tensor_elem;
  if (num_classes != kHseClasses) {
    LOGE("HSEmotion unexpected class number:%d", num_classes);
    return -1;
  }

  for (size_t b = 0; b < images.size(); b++) {
    float raw[kHseClasses] = {0};
    if (info.data_type == TDLDataType::FP32) {
      const float* ptr = tensor->getBatchPtr<float>(b);
      for (int i = 0; i < kHseClasses; i++) {
        raw[i] = ptr[i] * info.qscale;
      }
    } else if (info.data_type == TDLDataType::INT8) {
      const int8_t* ptr = tensor->getBatchPtr<int8_t>(b);
      for (int i = 0; i < kHseClasses; i++) {
        raw[i] = static_cast<float>(ptr[i]) * info.qscale;
      }
    } else if (info.data_type == TDLDataType::UINT8) {
      const uint8_t* ptr = tensor->getBatchPtr<uint8_t>(b);
      for (int i = 0; i < kHseClasses; i++) {
        raw[i] = static_cast<float>(ptr[i]) * info.qscale;
      }
    } else {
      LOGE("HSEmotion unsupported data type:%d",
           static_cast<int>(info.data_type));
      return -1;
    }

    std::vector<float> merged;
    mergeToSdkClasses(raw, merged);

    int argmax = static_cast<int>(std::distance(
        merged.begin(), std::max_element(merged.begin(), merged.end())));

    std::shared_ptr<ModelAttributeInfo> attr_info =
        std::make_shared<ModelAttributeInfo>();
    attr_info
        ->attributes[TDLObjectAttributeType::OBJECT_ATTRIBUTE_HUMAN_EMOTION] =
        static_cast<float>(argmax);
    out_datas.push_back(attr_info);
  }
  return 0;
}
