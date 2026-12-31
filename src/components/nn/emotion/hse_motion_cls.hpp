#pragma once

#include <string>
#include <vector>

#include "model/base_model.hpp"

/**
 * HSEmotion-B0 (EfficientNet-B0) 情绪分类模型
 *
 * 输入 : [1,3,224,224] NCHW, RGB，ImageNet 归一化已烘焙进 cvimodel
 * 输出 : 单张量 [1,8]，AffectNet 8 类 logits（未做 softmax）
 *        0 anger, 1 contempt, 2 disgust, 3 fear,
 *        4 happy, 5 neutral, 6 sad, 7 surprise
 *
 * 对外与现有接口保持一致：contempt 并入 disgust，输出 7 类索引，
 * 写入 OBJECT_ATTRIBUTE_HUMAN_EMOTION。
 */
class HSEmotion_CLS final : public BaseModel {
 public:
  HSEmotion_CLS();
  ~HSEmotion_CLS();

  int32_t outputParse(
      const std::vector<std::shared_ptr<BaseImage>>& images,
      std::vector<std::shared_ptr<ModelOutputInfo>>& out_datas) override;

  int32_t onModelOpened() override;

 private:
  std::string output_name_;
};
