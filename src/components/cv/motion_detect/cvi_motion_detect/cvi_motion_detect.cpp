#include <inttypes.h>
#include <sys/time.h>
#include <cstring>
#include <iostream>
#include <memory>

#include "common/ccl.hpp"
#include "common/morph_cpu.hpp"
#include "cvi_motion_detect.hpp"
#include "utils/tdl_log.hpp"

using namespace ive;

#if defined(__CV190X__)
// 5x5 十字结构元，与硬件 IVE FrameDiffMotion 的默认掩码一致
static const std::vector<int32_t> kMorphCross5x5 = {
    0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 1, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0};

// 默认走 TPU 形态学；TDL_MD_MORPH=cpu 可切到 CPU 实现用于对比
static bool useTpuMorph() {
  const char *mode = getenv("TDL_MD_MORPH");
  return !(mode != nullptr && strcmp(mode, "cpu") == 0);
}
#endif

// 只在真正分配过的情况下释放，避免对空句柄重复 free
static void freeImage(ive::IVEImage *img) {
  std::vector<CVI_U8 *> vaddr = img->getVAddr();
  if (!vaddr.empty() && vaddr[0] != NULL) {
    img->free();
  }
}

static int32_t VideoFrameCopy2Image(IVE *ive_instance, VIDEO_FRAME_INFO_S *src,
                                    IVEImage *tmp_ive_image, IVEImage *dst) {
  bool do_unmap = false;
  size_t image_size = src->stVFrame.u32Length[0] + src->stVFrame.u32Length[1] +
                      src->stVFrame.u32Length[2];
  if (src->stVFrame.pu8VirAddr[0] == NULL) {
    src->stVFrame.pu8VirAddr[0] =
        (CVI_U8 *)CVI_SYS_Mmap(src->stVFrame.u64PhyAddr[0], image_size);
    do_unmap = true;
  }
  int32_t ret = CVI_SUCCESS;
  ret = tmp_ive_image->fromFrame(
      src);  // would not allocat image buffer,only warp address
  if (ret != CVI_SUCCESS) {
    LOGE("CVI_IVE_VideoFrameInfo2Image fail %x\n", ret);
    if (do_unmap) {
      CVI_SYS_Munmap((void *)src->stVFrame.pu8VirAddr[0], image_size);
      src->stVFrame.pu8VirAddr[0] = NULL;
    }
    return CVI_FAILURE;
  }

  ret = ive_instance->dma(tmp_ive_image, dst);  // dma copy

  if (do_unmap) {
    CVI_SYS_Munmap((void *)src->stVFrame.pu8VirAddr[0], image_size);
    src->stVFrame.pu8VirAddr[0] = NULL;
  }

  if (ret != CVI_SUCCESS) {
    LOGE("CVI_IVE_DMA fail %x\n", ret);
    return CVI_FAILURE;
  }

  return CVI_SUCCESS;
}

CviMotionDetection::CviMotionDetection()
    : ive_instance_(nullptr),
      ccl_instance_(nullptr),
      im_width_(0),
      im_height_(0),
      use_roi_(false) {
  ive::IVE *ive_handle = new ive::IVE;
  if (ive_handle->init() != CVI_SUCCESS) {
    printf("IVE handle init failed.\n");
  }
  ive_instance_ = ive_handle;
  ccl_instance_ = createConnectInstance();

#if defined(__CV190X__)
  // 便于板端验证的小开关：不传则按输入帧原始尺寸处理
  const char *env_w = getenv("TDL_MD_WORK_W");
  const char *env_h = getenv("TDL_MD_WORK_H");
  if (env_w != nullptr && env_h != nullptr) {
    int32_t w = atoi(env_w);
    int32_t h = atoi(env_h);
    if (setWorkingSize(w, h) == 0) {
      LOGI("motion detection working size: %dx%d", work_width_, work_height_);
    }
  }
#endif
}

int32_t CviMotionDetection::setWorkingSize(int32_t width, int32_t height) {
#if defined(__CV190X__)
  if (width <= 0 || height <= 0) {
    return -1;
  }
  // 只对宽度做 16 对齐（IVE 内部按 WidthAlign 计算 stride），高度保持原样。
  // 例如 640x360 仍然是 640x360，不会被抬到 640x384 而多占 ION。
  work_width_ = ((width + 15) / 16) * 16;
  work_height_ = height;
  use_scaling_ = true;
  return 0;
#else
  // 其他平台的帧差与形态学都由硬件 IVE 完成，不支持降分辨率路径
  (void)width;
  (void)height;
  return -1;
#endif
}

CviMotionDetection::~CviMotionDetection() {
  freeImage(&background_img_);
  freeImage(&md_output_);
  freeImage(&md_temp_img_);
  freeImage(&scaled_src_img_);
  if (ive_instance_ != nullptr) {
    ive_instance_->destroy();
    delete ive_instance_;
    ive_instance_ = nullptr;
  }
  destroyConnectedComponent(ccl_instance_);
}

ive::IVEImage *CviMotionDetection::tempImage() {
  // 启用缩放时 scaled_src_img_ 在 frameDiff 之后已无用，直接当形态学临时图，
  // 避免再多分配一块 ION。
  if (use_scaling_ && scaled_src_img_.getVAddr()[0] != NULL) {
    return &scaled_src_img_;
  }
  return &md_temp_img_;
}

int32_t CviMotionDetection::setBackground(
    const std::shared_ptr<BaseImage> &background_image) {
  VIDEO_FRAME_INFO_S *video_frame =
      static_cast<VIDEO_FRAME_INFO_S *>(background_image->getInternalData());
  bool needs_reconstruction = false;
  if (background_img_.getVAddr()[0] == NULL ||
      md_output_.getVAddr()[0] == NULL ||
      video_frame->stVFrame.u32Width != im_width_ ||
      video_frame->stVFrame.u32Height != im_height_) {
    needs_reconstruction = true;
  }

  if (needs_reconstruction) {
    freeImage(&background_img_);
    freeImage(&md_output_);
    freeImage(&md_temp_img_);
    freeImage(&scaled_src_img_);
    int32_t ret = constructImages(video_frame);
    if (ret != CVI_SUCCESS) {
      LOGE("construct motion detection images failed: %x\n", ret);
      return ret;
    }
  }

  // 输入帧已经是工作尺寸时（例如 VPSS 直供）不做缩放，直接拷贝为背景
  bool need_scale =
      use_scaling_ &&
      (video_frame->stVFrame.u32Width != static_cast<CVI_U32>(work_width_) ||
       video_frame->stVFrame.u32Height != static_cast<CVI_U32>(work_height_));
  if (need_scale) {
    // 缩放到工作分辨率后再拷贝为背景
    bool do_unmap = false;
    size_t image_size = video_frame->stVFrame.u32Length[0] +
                        video_frame->stVFrame.u32Length[1] +
                        video_frame->stVFrame.u32Length[2];
    if (video_frame->stVFrame.pu8VirAddr[0] == NULL) {
      video_frame->stVFrame.pu8VirAddr[0] = (CVI_U8 *)CVI_SYS_Mmap(
          video_frame->stVFrame.u64PhyAddr[0], image_size);
      do_unmap = true;
    }
    int32_t ret = tmp_cpy_img_.fromFrame(video_frame);
    if (ret == CVI_SUCCESS) {
      ret = ive_instance_->resize(&tmp_cpy_img_, &scaled_src_img_);
      if (ret != CVI_SUCCESS) {
        LOGE("resize background failed: %d", ret);
      }
    }
    if (ret == CVI_SUCCESS) {
      // 缩放由 CPU 完成，需显式回写缓存后再交给 TPU 读取
      scaled_src_img_.bufFlush(ive_instance_);
      ret = ive_instance_->dma(&scaled_src_img_, &background_img_);
    }
    if (do_unmap) {
      CVI_SYS_Munmap((void *)video_frame->stVFrame.pu8VirAddr[0], image_size);
      video_frame->stVFrame.pu8VirAddr[0] = NULL;
    }
    return ret;
  }

  return VideoFrameCopy2Image(ive_instance_, video_frame, &tmp_cpy_img_,
                              &background_img_);
}

int32_t CviMotionDetection::detect(const std::shared_ptr<BaseImage> &image,
                                   uint8_t threshold, double min_area,
                                   std::vector<ObjectBoxInfo> &objs) {
  VIDEO_FRAME_INFO_S *video_frame =
      static_cast<VIDEO_FRAME_INFO_S *>(image->getInternalData());

  if (video_frame->stVFrame.u32Height != im_height_ ||
      video_frame->stVFrame.u32Width != im_width_) {
    LOGE(
        "Height and width of frame isn't equal to background image in "
        "CviMotionDetection\n");
    return CVI_FAILURE;
  }
  if (video_frame->stVFrame.enPixelFormat != PIXEL_FORMAT_YUV_400) {
    LOGE("processed image format should be PIXEL_FORMAT_YUV_400,got %d\n",
         int(video_frame->stVFrame.enPixelFormat));
    return CVI_FAILURE;
  }
  md_timer_.TicToc("start");
  int32_t ret = CVI_SUCCESS;

  bool do_unmap_src = false;
  size_t image_size = video_frame->stVFrame.u32Length[0] +
                      video_frame->stVFrame.u32Length[1] +
                      video_frame->stVFrame.u32Length[2];
  if (video_frame->stVFrame.pu8VirAddr[0] == NULL) {
    video_frame->stVFrame.pu8VirAddr[0] =
        (CVI_U8 *)CVI_SYS_Mmap(video_frame->stVFrame.u64PhyAddr[0], image_size);
    do_unmap_src = true;
  }
  // 失败路径统一走这里：把本次为帧建立的映射还掉，并复位虚地址
  auto releaseSrc = [&]() {
    if (do_unmap_src) {
      CVI_SYS_Munmap((void *)video_frame->stVFrame.pu8VirAddr[0], image_size);
      video_frame->stVFrame.pu8VirAddr[0] = NULL;
    }
  };

  ret = tmp_src_img_.fromFrame(video_frame);
  if (ret != CVI_SUCCESS) {
    LOGE("Convert frame to IVE_IMAGE_S fail %x\n", ret);
    releaseSrc();
    return CVI_FAILURE;
  }
  ive::IVEImage *cur_img = &tmp_src_img_;
  // 输入帧已经是工作尺寸时（例如 VPSS 直供）不再缩放，零拷贝直接算帧差
  bool need_scale =
      use_scaling_ &&
      (video_frame->stVFrame.u32Width != static_cast<CVI_U32>(work_width_) ||
       video_frame->stVFrame.u32Height != static_cast<CVI_U32>(work_height_));
  if (need_scale) {
    ret = ive_instance_->resize(&tmp_src_img_, &scaled_src_img_);
    if (ret != CVI_SUCCESS) {
      LOGE("resize detect frame failed: %d", ret);
      releaseSrc();
      return CVI_FAILURE;
    }
    // 缩放由 CPU 完成，需显式回写缓存后再交给 TPU 读取
    scaled_src_img_.bufFlush(ive_instance_);
    cur_img = &scaled_src_img_;
  }
  md_timer_.TicToc("preprocess");
  ret = ive_instance_->frameDiff(cur_img, &background_img_, &md_output_,
                                 threshold);

  md_timer_.TicToc("tpu_ive");
  releaseSrc();

  if (ret != CVI_SUCCESS) {
    LOGE("failed to do frame difference ret=%d\n", ret);
    return CVI_FAILURE;
  }

  md_output_.bufRequest(ive_instance_);
  int wstride = md_output_.getStride()[0];
  int det_w = md_output_.getWidth();
  int det_h = md_output_.getHeight();
#if defined(__CV190X__)
  // 与 cv184x 版一致：先腐蚀去噪点，再膨胀把断裂目标连回。
  if (useTpuMorph()) {
    // TPU 路径：CVI_IVE_Erode/Dilate 内部已补二值化，全程不下 CPU
    ive::IVEImage *tmp_img = tempImage();
    ret = ive_instance_->erode(&md_output_, tmp_img, kMorphCross5x5);
    if (ret == CVI_SUCCESS) {
      ret = ive_instance_->dilate(tmp_img, &md_output_, kMorphCross5x5);
    }
    if (ret != CVI_SUCCESS) {
      LOGE("tpu morph failed: %d\n", ret);
      return CVI_FAILURE;
    }
    md_output_.bufRequest(ive_instance_);
  } else {
    // CPU 退路（TDL_MD_MORPH=cpu）：结果与 OpenCV 逐像素一致
    size_t need = static_cast<size_t>(wstride) * det_h;
    if (morph_scratch_.size() < need) {
      morph_scratch_.assign(need, 0);
    }
    md_morph::openCross5x5(md_output_.getVAddr()[0], morph_scratch_.data(),
                           det_w, det_h, wstride);
  }
#endif
  // 工作分辨率与原图之间的比例，用于 ROI 映射和输出框还原
  float sx = static_cast<float>(im_width_) / static_cast<float>(det_w);
  float sy = static_cast<float>(im_height_) / static_cast<float>(det_h);
  // min_area 以原图分辨率的像素面积给出；降分辨率后连通域面积会等比缩小，
  // 这里按工作尺寸换算，避免小目标被误判为噪声。
  int area_thresh = static_cast<int>(min_area);
  if (use_scaling_) {
    double ratio = (static_cast<double>(det_w) * det_h) /
                   (static_cast<double>(im_width_) * im_height_);
    area_thresh = static_cast<int>(min_area * ratio);
    if (area_thresh < 1) {
      area_thresh = 1;
    }
  }
  int num_boxes = 0;
  int *p_boxes = nullptr;

  if (use_roi_) {
    int offsetx = 0, offsety = 0, offset = 0;
    int imw = det_w;
    int imh = det_h;
    objs.clear();
    for (uint8_t i = 0; i < roi_s_.size(); i++) {
      auto pnt = roi_s_[i];
      // ROI 以原图坐标给出，换算到工作分辨率
      int rx1 = static_cast<int>(pnt.x1 / sx);
      int ry1 = static_cast<int>(pnt.y1 / sy);
      int rx2 = static_cast<int>(pnt.x2 / sx);
      int ry2 = static_cast<int>(pnt.y2 / sy);
      offsetx = rx1;
      offsety = ry1;
      offset = ry1 * wstride + rx1;
      imw = rx2 - rx1;
      imh = ry2 - ry1;
      p_boxes = extractConnectedComponent(md_output_.getVAddr()[0] + offset,
                                          imw, imh, wstride, area_thresh,
                                          ccl_instance_, &num_boxes);
      for (uint32_t j = 0; j < (uint32_t)num_boxes; ++j) {
        ObjectBoxInfo box;
        box.x1 = (p_boxes[j * 5 + 2] + offsetx) * sx;
        box.y1 = (p_boxes[j * 5 + 1] + offsety) * sy;
        box.x2 = (p_boxes[j * 5 + 4] + offsetx) * sx;
        box.y2 = (p_boxes[j * 5 + 3] + offsety) * sy;
        objs.push_back(box);
      }
    }
  } else {
    p_boxes = extractConnectedComponent(md_output_.getVAddr()[0], det_w, det_h,
                                        wstride, area_thresh, ccl_instance_,
                                        &num_boxes);
    objs.clear();
    for (uint32_t j = 0; j < (uint32_t)num_boxes; ++j) {
      ObjectBoxInfo box;
      box.x1 = p_boxes[j * 5 + 2] * sx;
      box.y1 = p_boxes[j * 5 + 1] * sy;
      box.x2 = p_boxes[j * 5 + 4] * sx;
      box.y2 = p_boxes[j * 5 + 3] * sy;
      objs.push_back(box);
    }
  }
  md_timer_.TicToc("post");
  return CVI_SUCCESS;
}

int32_t CviMotionDetection::setROI(const std::vector<ObjectBoxInfo> &_roi_s) {
  if (_roi_s.size() == 0) {
    use_roi_ = false;
    return CVI_FAILURE;
  }
  // ROI 以原图坐标给出；im_width_ 尚未初始化时退回检测图尺寸
  int imw = im_width_ > 0 ? static_cast<int>(im_width_)
                          : static_cast<int>(md_output_.getWidth());
  int imh = im_height_ > 0 ? static_cast<int>(im_height_)
                           : static_cast<int>(md_output_.getHeight());

  for (auto i = 0; i < _roi_s.size(); i++) {
    auto p = _roi_s[i];
    if (p.x2 < p.x1 || p.x1 < 0 || p.x2 >= imw) {
      use_roi_ = false;
      LOGE("roi[%d] x overflow,x1:%f,x2:%f,imgw:%d\n", i, p.x1, p.x2,
           md_output_.getWidth());
      return CVI_FAILURE;
    }
    if (p.y2 < p.y1 || p.y1 < 0 || p.y2 >= imh) {
      use_roi_ = false;
      LOGE("roi[%d] y overflow,y1:%f,y2:%f,imgw:%d\n", i, p.y1, p.y2,
           md_output_.getHeight());
      return CVI_FAILURE;
    }
  }

  roi_s_ = _roi_s;
  use_roi_ = true;
  return md_output_.setZero(ive_instance_);
}

int32_t CviMotionDetection::constructImages(VIDEO_FRAME_INFO_S *init_frame) {
  im_width_ = init_frame->stVFrame.u32Width;
  im_height_ = init_frame->stVFrame.u32Height;
  // 背景图与差分图按工作分辨率创建；未启用缩放时即原图尺寸
  uint32_t work_w =
      use_scaling_ ? static_cast<uint32_t>(work_width_) : im_width_;
  uint32_t work_h =
      use_scaling_ ? static_cast<uint32_t>(work_height_) : im_height_;
  // 工作尺寸超过源尺寸时收敛回源尺寸，避免无意义放大；同步回成员变量，
  // 保证 detect / setBackground 里的"是否需要缩放"判断与实际分配的图一致
  if (work_w > im_width_) {
    work_w = im_width_;
  }
  if (work_h > im_height_) {
    work_h = im_height_;
  }
  if (use_scaling_) {
    work_width_ = static_cast<int32_t>(work_w);
    work_height_ = static_cast<int32_t>(work_h);
  }
  int32_t ret = CVI_SUCCESS;

  m_padding_.left = ive_instance_->getAlignedWidth(1);  // 16
  m_padding_.right = 1;
  m_padding_.top = 1;
  m_padding_.bottom = 1;
  memset((void *)&m_padding_, 0, sizeof(m_padding_));

  // create image with padding (1, 1, 1, 1).
  uint32_t extend_aligned_width = work_w + m_padding_.left + m_padding_.right;
  uint32_t extend_aligned_height = work_h + m_padding_.top + m_padding_.bottom;
  ret = md_output_.create(ive_instance_, ive::ImageType::U8C1,
                          extend_aligned_width, extend_aligned_height, true);
  if (ret != CVI_SUCCESS) {
    LOGE("Cannot create buffer image in CviMotionDetection, ret=0x%x\n", ret);
    return CVI_FAILURE;
  }
  ret = background_img_.create(ive_instance_, ive::ImageType::U8C1, work_w,
                               work_h);
  if (ret != CVI_SUCCESS) {
    LOGE("Cannot create buffer image in CviMotionDetection, ret=0x%x\n", ret);
    return CVI_FAILURE;
  }
  if (use_scaling_) {
    ret = scaled_src_img_.create(ive_instance_, ive::ImageType::U8C1, work_w,
                                 work_h);
    if (ret != CVI_SUCCESS) {
      LOGE("Cannot create scaled image in CviMotionDetection, ret=0x%x\n", ret);
      return CVI_FAILURE;
    }
    LOGI("motion detection runs at working size %ux%u (source %ux%u)", work_w,
         work_h, im_width_, im_height_);
  } else {
    // 未启用缩放时形态学临时图单独分配；启用缩放时复用 scaled_src_img_
    ret = md_temp_img_.create(ive_instance_, ive::ImageType::U8C1, work_w,
                              work_h);
    if (ret != CVI_SUCCESS) {
      LOGE("Cannot create temp image in CviMotionDetection, ret=0x%x\n", ret);
      return CVI_FAILURE;
    }
  }
#if defined(__CV190X__)
  // CPU 退路（TDL_MD_MORPH=cpu）用的临时区，按差分图的实际 stride 预留；
  // 默认的 TPU 形态学路径不需要这块 CPU 内存。
  if (!useTpuMorph()) {
    size_t scratch_size =
        static_cast<size_t>(md_output_.getStride()[0]) * md_output_.getHeight();
    morph_scratch_.assign(scratch_size, 0);
  }
#endif
  return CVI_SUCCESS;
}

bool CviMotionDetection::isROIEmpty() { return roi_s_.empty(); }
