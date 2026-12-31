#pragma once
#include <memory>

#include "cv/motion_detect/motion_detect.hpp"
#include "utils/ive.hpp"
#include "utils/profiler.hpp"

struct Padding {
  uint32_t left;
  uint32_t top;
  uint32_t right;
  uint32_t bottom;
};

class CviMotionDetection : public MotionDetection {
 public:
  CviMotionDetection();
  ~CviMotionDetection();
  int32_t setBackground(
      const std::shared_ptr<BaseImage> &background_image) override;
  int32_t setROI(const std::vector<ObjectBoxInfo> &_roi_s) override;
  // 内部先缩放再检测，降低计算量与 ION 占用；width 向上对齐到 16 的倍数，
  // 高度保持不变（避免 640x360 被抬高到 640x384 而多占 ION）。
  int32_t setWorkingSize(int32_t width, int32_t height) override;
  int32_t detect(const std::shared_ptr<BaseImage> &image, uint8_t threshold,
                 double min_area, std::vector<ObjectBoxInfo> &objs) override;
  bool isROIEmpty() override;

 private:
  int32_t constructImages(VIDEO_FRAME_INFO_S *init_frame);
  // 形态学临时图：启用缩放时复用缩放中间图，避免多占一块 ION
  ive::IVEImage *tempImage();

  ive::IVE *ive_instance_;
  void *ccl_instance_;
  ive::IVEImage background_img_;
  ive::IVEImage md_output_;
  ive::IVEImage md_temp_img_;
  ive::IVEImage tmp_cpy_img_;
  ive::IVEImage tmp_src_img_;
  // 降分辨率工作路径：缩放后的当前帧
  ive::IVEImage scaled_src_img_;
  uint32_t im_width_;
  uint32_t im_height_;
  int32_t work_width_ = 0;
  int32_t work_height_ = 0;
  bool use_scaling_ = false;
  std::vector<ObjectBoxInfo> roi_s_;

  Padding m_padding_;
  bool use_roi_ = false;
  // 形态学（开运算）临时区，位于 CPU 堆，不占 ION
  std::vector<uint8_t> morph_scratch_;
  Timer md_timer_;
};
