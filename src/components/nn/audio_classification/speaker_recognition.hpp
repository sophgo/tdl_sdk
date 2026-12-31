#ifndef SPEAKER_RECOGNITION_HPP
#define SPEAKER_RECOGNITION_HPP

#include <atomic>

#include "feature-fbank.h"
#include "model/base_model.hpp"
#include "online-feature.h"

class SpeakerRecognition : public BaseModel {
 public:
  SpeakerRecognition();
  virtual ~SpeakerRecognition();

  int32_t setupNetwork(NetParam &net_param) override;
  int32_t inference(
      const std::vector<std::shared_ptr<BaseImage>> &images,
      std::vector<std::shared_ptr<ModelOutputInfo>> &out_datas,
      const std::map<std::string, float> &parameters = {}) override;
  int32_t outputParse(
      const std::vector<std::shared_ptr<BaseImage>> &images,
      std::vector<std::shared_ptr<ModelOutputInfo>> &out_datas) override;
  int32_t onModelOpened() override;

  // 预处理：写 FBank 特征到输入 tensor（FP32 直接写，INT8 量化后写）
  int32_t preprocessToTensor(const std::shared_ptr<BaseImage> &image);
  // TPU 推理：forward + outputParse
  std::vector<std::shared_ptr<ModelOutputInfo>> forwardTensor();

  // 批量评测统计（短音频补零 / 长音频截断次数）
  int getPaddedCount() const { return padded_count_; }
  int getTruncatedCount() const { return truncated_count_; }

 private:
  knf::FbankOptions
      fbank_opts_;  // FBank 配置（每次 inference 新建局部 OnlineFbank）
  int sample_rate_ = 16000;        // 16kHz
  float frame_length_ms_ = 25.0f;  // FBank 帧长（ms）
  float frame_shift_ms_ = 10.0f;   // FBank 帧移（ms）
  int num_mel_ =
      80;  // FBank 滤波器组数量（= feature_dim_，从模型输入形状反推）
  int segment_size_;  // 模型输入帧数（T），从 input tensor shape[1] 反推
  int feature_dim_;  // 模型输入特征维（C），= num_mel_
  float qscale_ = 1.0f;  // 输入量化 scale（缓存，避免多线程 net_ 访问）
  int max_samples_ =
      0;  // 模型最多处理采样点数，精确计算:
          // (segment_size_-1)*frame_shift_samples + frame_length_samples
  std::atomic<int> padded_count_{0};  // 短音频补零次数（多线程安全）
  std::atomic<int> truncated_count_{0};  // 长音频截断次数（多线程安全）
};

#endif  // SPEAKER_RECOGNITION_HPP
