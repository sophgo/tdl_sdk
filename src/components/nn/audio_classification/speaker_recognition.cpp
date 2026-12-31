#include "audio_classification/speaker_recognition.hpp"
#include "utils/tdl_log.hpp"

SpeakerRecognition::SpeakerRecognition() {
  // FBank 配置在 onModelOpened() 中根据模型输入形状创建
}

SpeakerRecognition::~SpeakerRecognition() {}

int32_t SpeakerRecognition::setupNetwork(NetParam &net_param) {
  net_ = NetFactory::createNet(net_param, net_param.platform);
  int32_t ret = net_->setup();
  if (ret != 0) {
    LOGE("SpeakerRecognition Net setup failed");
    return ret;
  }
  return 0;
}

int32_t SpeakerRecognition::onModelOpened() {
  std::string input_layer = net_->getInputNames()[0];
  const TensorInfo &tinfo = net_->getTensorInfo(input_layer);
  // input shape: [batch, T, C] or [batch, 1, T, C]
  // T = 帧数（segment_size_），C = FBank 维数（feature_dim_）
  {
    std::string shape_str;
    for (size_t d = 0; d < tinfo.shape.size(); ++d) {
      shape_str += std::to_string(tinfo.shape[d]) + " ";
    }
    LOGI("SpeakerRecognition: input shape = [%s], dims=%zu", shape_str.c_str(),
         tinfo.shape.size());
  }

  if (tinfo.shape.size() == 4) {
    // SDK 将 3D [batch, T, C] 扩展为 4D [batch, T, C, 1]（尾部补 1）
    segment_size_ = tinfo.shape[1];  // T
    feature_dim_ = tinfo.shape[2];   // C
  } else if (tinfo.shape.size() == 3) {
    // [batch, T, C]
    segment_size_ = tinfo.shape[1];  // T
    feature_dim_ = tinfo.shape[2];   // C
  } else {
    LOGE("SpeakerRecognition: expected 3D or 4D input, got %zu dims",
         tinfo.shape.size());
    return -1;
  }
  num_mel_ = feature_dim_;
  qscale_ = tinfo.qscale;  // 缓存量化 scale，避免多线程 net_ 访问

  LOGI("SpeakerRecognition: segment_size=%d, num_mel=%d", segment_size_,
       num_mel_);

  // 从 custom_config 读取可选配置
  auto &parameters = net_param_.model_config.custom_config_i;
  if (parameters.find("sample_rate") != parameters.end()) {
    sample_rate_ = static_cast<int>(parameters.at("sample_rate"));
  }
  // 注意：num_mel_ 由模型输入 tensor shape 决定，不允许外部覆盖，
  // 否则 FBank 特征维数与模型输入不匹配

  // 精确计算模型最大处理采样点数
  // snip_edges=false 时: N 个采样点产生 (N - frame_length) / frame_shift + 1 帧
  // 需要 segment_size_ 帧 → 至少 (segment_size_-1) * frame_shift + frame_length
  // 采样点
  int frame_length_samples =
      static_cast<int>(frame_length_ms_ * sample_rate_ / 1000);
  int frame_shift_samples =
      static_cast<int>(frame_shift_ms_ * sample_rate_ / 1000);
  max_samples_ =
      (segment_size_ - 1) * frame_shift_samples + frame_length_samples;

  // 构建 FBank 配置（显式设置所有关键参数）
  fbank_opts_.frame_opts.dither = 0.0f;
  fbank_opts_.frame_opts.snip_edges = false;
  fbank_opts_.frame_opts.samp_freq = sample_rate_;
  fbank_opts_.frame_opts.window_type = "hamming";
  fbank_opts_.frame_opts.frame_length_ms = frame_length_ms_;
  fbank_opts_.frame_opts.frame_shift_ms = frame_shift_ms_;
  fbank_opts_.frame_opts.preemph_coeff = 0.97f;
  fbank_opts_.mel_opts.num_bins = num_mel_;
  fbank_opts_.mel_opts.low_freq = 20.0f;
  fbank_opts_.mel_opts.high_freq = sample_rate_ / 2;
  fbank_opts_.energy_floor = 0.0f;

  return 0;
}

int32_t SpeakerRecognition::inference(
    const std::vector<std::shared_ptr<BaseImage>> &images,
    std::vector<std::shared_ptr<ModelOutputInfo>> &out_datas,
    const std::map<std::string, float> &parameters) {
  for (auto &image : images) {
    model_timer_.TicToc("runstart");

    int32_t ret = preprocessToTensor(image);
    if (ret != 0) {
      LOGE("preprocessToTensor failed");
      return -1;
    }

    model_timer_.TicToc("preprocess");

    auto batch_results = forwardTensor();

    model_timer_.TicToc("post");

    out_datas.insert(out_datas.end(), batch_results.begin(),
                     batch_results.end());
  }

  return 0;
}

int32_t SpeakerRecognition::preprocessToTensor(
    const std::shared_ptr<BaseImage> &image) {
  int img_width = image->getWidth() / 2;  // unit: 16 bits = 2 bytes
  int img_height = image->getHeight();
  short *temp_buffer = (short *)image->getVirtualAddress()[0];
  int sample_count = img_width * img_height;

  // 1. int16 PCM -> float
  std::vector<float> float_buffer(sample_count);
  for (int i = 0; i < sample_count; i++) {
    float_buffer[i] = static_cast<float>(temp_buffer[i]) / 32768.0f;
  }

  // 2. 截断过长音频，短音频不补零（在特征层面补零）
  if (sample_count == 0) {
    return -1;
  }
  if (sample_count > max_samples_) {
    truncated_count_++;
    float_buffer.resize(max_samples_);
    sample_count = max_samples_;
  } else if (sample_count < max_samples_) {
    padded_count_++;
  }

  // 3. FBank 特征提取
  knf::OnlineFbank fbank(fbank_opts_);
  fbank.AcceptWaveform(sample_rate_, float_buffer.data(), sample_count);
  int num_frames = fbank.NumFramesReady();
  num_frames = std::min(num_frames, segment_size_);

  // 4. 逐句均值归一化：只对有效帧求均值
  std::vector<float> utt_mean(num_mel_, 0.0f);
  for (int j = 0; j < num_frames; j++) {
    const float *frame = fbank.GetFrame(j);
    for (int k = 0; k < num_mel_; k++) {
      utt_mean[k] += frame[k];
    }
  }
  for (int k = 0; k < num_mel_; k++) {
    utt_mean[k] /= num_frames;
  }

  // 5. 写输入 tensor（FP32 直接写 float，INT8 量化后写 int8）
  std::string input_layer = net_->getInputNames()[0];
  const TensorInfo &tinfo = net_->getTensorInfo(input_layer);

  if (tinfo.data_type == TDLDataType::FP32) {
    float *input_ptr = reinterpret_cast<float *>(tinfo.sys_mem);
    for (int j = 0; j < num_frames; j++) {
      const float *frame = fbank.GetFrame(j);
      for (int k = 0; k < num_mel_; k++) {
        input_ptr[j * num_mel_ + k] = frame[k] - utt_mean[k];
      }
    }
    memset(input_ptr + num_frames * num_mel_, 0,
           (segment_size_ - num_frames) * num_mel_ * sizeof(float));
  } else if (tinfo.data_type == TDLDataType::INT8) {
    int8_t *input_ptr = reinterpret_cast<int8_t *>(tinfo.sys_mem);
    for (int j = 0; j < num_frames; j++) {
      const float *frame = fbank.GetFrame(j);
      for (int k = 0; k < num_mel_; k++) {
        float val = (frame[k] - utt_mean[k]) * qscale_;
        input_ptr[j * num_mel_ + k] =
            static_cast<int8_t>(std::max(-128.0f, std::min(127.0f, val)));
      }
    }
    memset(input_ptr + num_frames * num_mel_, 0,
           (segment_size_ - num_frames) * num_mel_ * sizeof(int8_t));
  } else {
    LOGE("Unsupported input data type: %d", (int)tinfo.data_type);
    return -1;
  }

  return 0;
}

std::vector<std::shared_ptr<ModelOutputInfo>>
SpeakerRecognition::forwardTensor() {
  // TPU 推理
  net_->updateInputTensors();
  net_->forward();
  model_timer_.TicToc("tpu");
  net_->updateOutputTensors();

  // 后处理
  std::vector<std::shared_ptr<BaseImage>> dummy_images = {};
  std::vector<std::shared_ptr<ModelOutputInfo>> batch_results;
  outputParse(dummy_images, batch_results);
  return batch_results;
}

int32_t SpeakerRecognition::outputParse(
    const std::vector<std::shared_ptr<BaseImage>> &images,
    std::vector<std::shared_ptr<ModelOutputInfo>> &out_datas) {
  std::string output_layer = net_->getOutputNames()[0];
  const TensorInfo &tinfo = net_->getTensorInfo(output_layer);
  int batch_elem_num = 1;
  for (size_t d = 1; d < tinfo.shape.size(); d++) {
    batch_elem_num *= tinfo.shape[d];
  }

  for (size_t b = 0; b < (size_t)tinfo.shape[0]; b++) {
    std::shared_ptr<ModelFeatureInfo> feature_meta =
        std::make_shared<ModelFeatureInfo>();
    feature_meta->embedding_num = batch_elem_num;
    feature_meta->embedding_type = tinfo.data_type;

    std::shared_ptr<BaseTensor> output_tensor =
        net_->getOutputTensor(output_layer);

    if (tinfo.data_type == TDLDataType::FP32) {
      feature_meta->embedding = new uint8_t[batch_elem_num * sizeof(float)];
      memcpy(feature_meta->embedding, output_tensor->getBatchPtr<float>(b),
             batch_elem_num * sizeof(float));
    } else if (tinfo.data_type == TDLDataType::INT8) {
      feature_meta->embedding = new uint8_t[batch_elem_num * sizeof(int8_t)];
      memcpy(feature_meta->embedding, output_tensor->getBatchPtr<int8_t>(b),
             batch_elem_num * sizeof(int8_t));
    } else if (tinfo.data_type == TDLDataType::UINT8) {
      feature_meta->embedding = new uint8_t[batch_elem_num * sizeof(uint8_t)];
      memcpy(feature_meta->embedding, output_tensor->getBatchPtr<uint8_t>(b),
             batch_elem_num * sizeof(uint8_t));
    } else if (tinfo.data_type == TDLDataType::BF16) {
      // BF16 → FP32 转换，存储为 float，embedding_type 标为 FP32
      feature_meta->embedding = new uint8_t[batch_elem_num * sizeof(float)];
      const uint16_t *src = output_tensor->getBatchPtr<uint16_t>(b);
      float *dst = reinterpret_cast<float *>(feature_meta->embedding);
      for (int i = 0; i < batch_elem_num; i++) {
        uint32_t bits = static_cast<uint32_t>(src[i]) << 16;
        dst[i] = *reinterpret_cast<float *>(&bits);
      }
      feature_meta->embedding_type = TDLDataType::FP32;
    } else {
      LOGE("Unsupported embedding data type: %d", (int)tinfo.data_type);
      return -1;
    }

    out_datas.push_back(feature_meta);
  }

  return 0;
}
