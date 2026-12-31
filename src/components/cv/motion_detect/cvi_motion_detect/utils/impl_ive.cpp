#if defined(__CV190X__)
#include <ive.h>
#else
#include <cvi_ive.h>
#endif
#include <stdint.h>
#include <string.h>
#include <string>

#include "impl_ive.hpp"
#include "utils/tdl_log.hpp"

#ifndef LUMA_PHY_ALIGN
#define LUMA_PHY_ALIGN 16
#endif

// 硬件 IVE（CV181X 等）与 TPU IVE（CV190X）的图像结构字段名不同：
//   硬件 IVE：u64VirAddr / u32Stride / u32Width / u32Height
//   TPU IVE ：pu8VirAddr / u16Stride / u16Width / u16Height
#if defined(__CV190X__)
#define IVE_IMG_VADDR(img, i) ((img).pu8VirAddr[i])
#define IVE_IMG_VADDR64(img, i) \
  static_cast<CVI_U64>(reinterpret_cast<uintptr_t>((img).pu8VirAddr[i]))
#define IVE_IMG_STRIDE(img, i) ((img).u16Stride[i])
#define IVE_IMG_WIDTH(img) ((img).u16Width)
#define IVE_IMG_HEIGHT(img) ((img).u16Height)
#else
#define IVE_IMG_VADDR(img, i) \
  reinterpret_cast<CVI_U8 *>(static_cast<uintptr_t>((img).u64VirAddr[i]))
#define IVE_IMG_VADDR64(img, i) ((img).u64VirAddr[i])
#define IVE_IMG_STRIDE(img, i) ((img).u32Stride[i])
#define IVE_IMG_WIDTH(img) ((img).u32Width)
#define IVE_IMG_HEIGHT(img) ((img).u32Height)
#endif

namespace ive {

class HWIVEImage : public IVEImageImpl {
 public:
  HWIVEImage();
  virtual ~HWIVEImage() = default;
  HWIVEImage(const HWIVEImage &other) = delete;
  HWIVEImage &operator=(const HWIVEImage &other) = delete;

  virtual void *getHandle() override;
  // virtual int32_t toFrame(VIDEO_FRAME_INFO_S *frame,
  //                         bool invertPackage = false) override;
  virtual int32_t fromFrame(VIDEO_FRAME_INFO_S *frame) override;
  virtual int32_t bufFlush(IVEImpl *ive_instance) override;
  virtual int32_t bufRequest(IVEImpl *ive_instance) override;
  virtual int32_t create(IVEImpl *ive_instance, ImageType enType,
                         CVI_U16 u16Width, CVI_U16 u16Height,
                         bool cached) override;
  virtual int32_t create(IVEImpl *ive_instance, ImageType enType,
                         CVI_U16 u16Width, CVI_U16 u16Height, IVEImageImpl *buf,
                         bool cached) override;
  virtual int32_t create(IVEImpl *ive_instance) override;
  virtual int32_t free() override;
  static IVE_IMAGE_TYPE_E convert(ImageType type);
  static ImageType convert(IVE_IMAGE_TYPE_E type);
  virtual int32_t write(const std::string &fname) override;
  virtual CVI_U32 getHeight() override;
  virtual CVI_U32 getWidth() override;
  virtual std::vector<CVI_U32> getStride() override;
  virtual std::vector<CVI_U8 *> getVAddr() override;
  virtual std::vector<CVI_U64> getPAddr() override;
  virtual ImageType getType() override;

 private:
  IVE_IMAGE_S ive_image;
  IVE_HANDLE m_handle;
};

class HWIVE : public IVEImpl {
 public:
  HWIVE();
  virtual ~HWIVE() = default;
  HWIVE(const HWIVE &other) = delete;
  HWIVE &operator=(const HWIVE &other) = delete;

  virtual int32_t init() override;
  virtual int32_t destroy() override;

  // virtual int32_t fillConst(IVEImageImpl *pSrc, float value) override;
  virtual int32_t dma(IVEImageImpl *pSrc, IVEImageImpl *pDst,
                      DMAMode mode = DIRECT_COPY, CVI_U64 u64Val = 0,
                      CVI_U8 u8HorSegSize = 0, CVI_U8 u8ElemSize = 0,
                      CVI_U8 u8VerSegRows = 0) override;
  // virtual int32_t sub(IVEImageImpl *pSrc1, IVEImageImpl *pSrc2,
  //                     IVEImageImpl *pDst, SubMode mode = ABS) override;
  virtual CVI_U32 getWidthAlign() override;
  // virtual int32_t roi(IVEImageImpl *pSrc, IVEImageImpl *pDst, uint32_t x1,
  //                     uint32_t x2, uint32_t y1, uint32_t y2) override;
  // virtual int32_t andImage(IVEImageImpl *pSrc1, IVEImageImpl *pSrc2,
  //                          IVEImageImpl *pDst) override;
  // virtual int32_t orImage(IVEImageImpl *pSrc1, IVEImageImpl *pSrc2,
  //                         IVEImageImpl *pDst) override;
  // virtual int32_t erode(IVEImageImpl *pSrc1, IVEImageImpl *pDst,
  //                       const std::vector<int32_t> &mask) override;
  // virtual int32_t dilate(IVEImageImpl *pSrc1, IVEImageImpl *pDst,
  //                        const std::vector<int32_t> &mask) override;
  // virtual int32_t add(IVEImageImpl *pSrc1, IVEImageImpl *pSrc2,
  //                     IVEImageImpl *pDst, float alpha = 1.0,
  //                     float beta = 1.0) override;
  // virtual int32_t add(
  //     IVEImageImpl *pSrc1, IVEImageImpl *pSrc2, IVEImageImpl *pDst,
  //     unsigned short alpha = std::numeric_limits<unsigned short>::max(),
  //     unsigned short beta =
  //         std::numeric_limits<unsigned short>::max()) override;
  // virtual int32_t thresh(IVEImageImpl *pSrc, IVEImageImpl *pDst,
  //                        ThreshMode mode, CVI_U8 u8LowThr, CVI_U8 u8HighThr,
  //                        CVI_U8 u8MinVal, CVI_U8 u8MidVal,
  //                        CVI_U8 u8MaxVal) override;
  virtual int32_t frameDiff(IVEImageImpl *pSrc1, IVEImageImpl *pSrc2,
                            IVEImageImpl *pDst, CVI_U8 threshold) override;
  virtual int32_t resize(IVEImageImpl *pSrc, IVEImageImpl *pDst) override;
  virtual int32_t erode(IVEImageImpl *pSrc, IVEImageImpl *pDst,
                        const std::vector<int32_t> &mask) override;
  virtual int32_t dilate(IVEImageImpl *pSrc, IVEImageImpl *pDst,
                         const std::vector<int32_t> &mask) override;

  virtual void *getHandle() override;

  // helper function for conversion of IVE types.
  static IVE_THRESH_MODE_E convert(ThreshMode mode);
  static IVE_SUB_MODE_E convert(SubMode mode);
  static IVE_DMA_MODE_E convert(DMAMode mode);

 private:
  IVE_HANDLE m_handle;
};

#define UNWRAP(x) reinterpret_cast<IVE_IMAGE_S *>((x->getHandle()))

IVEImageImpl *IVEImageImpl::create() { return new HWIVEImage; }

HWIVEImage::HWIVEImage() : m_handle(NULL) {
  memset(&ive_image, 0, sizeof(IVE_IMAGE_S));
}

void *HWIVEImage::getHandle() { return &ive_image; }

int32_t HWIVEImage::bufFlush(IVEImpl *ive_instance) {
  m_handle = reinterpret_cast<IVE_HANDLE>(ive_instance->getHandle());
  return CVI_IVE_BufFlush(m_handle, &ive_image);
}

int32_t HWIVEImage::bufRequest(IVEImpl *ive_instance) {
  m_handle = reinterpret_cast<IVE_HANDLE>(ive_instance->getHandle());
  return CVI_IVE_BufRequest(m_handle, &ive_image);
}

int32_t HWIVEImage::create(IVEImpl *ive_instance, ImageType enType,
                           CVI_U16 u16Width, CVI_U16 u16Height, bool cached) {
  auto m_handle_ = reinterpret_cast<IVE_HANDLE>(ive_instance->getHandle());
  if (m_handle_ == NULL) {
    LOGE("create cached  handle should not be null\n");
    return CVI_FAILURE;
  }
  m_handle = m_handle_;
#if defined(__CV190X__)
  // TPU IVE 不提供 CVI_IVE_CreateImage_Cached，统一走普通分配；
  // 缓存一致性由 CVI_IVE_BufFlush / CVI_IVE_BufRequest 负责。
  (void)cached;
  return CVI_IVE_CreateImage(m_handle, &ive_image, convert(enType), u16Width,
                             u16Height);
#else
  if (cached) {
    return CVI_IVE_CreateImage_Cached(m_handle, &ive_image, convert(enType),
                                      u16Width, u16Height);
  } else {
    return CVI_IVE_CreateImage(m_handle, &ive_image, convert(enType), u16Width,
                               u16Height);
  }
#endif
}

int32_t HWIVEImage::create(IVEImpl *ive_instance, ImageType enType,
                           CVI_U16 u16Width, CVI_U16 u16Height,
                           IVEImageImpl *buf, bool cached) {
  auto m_handle_ = reinterpret_cast<IVE_HANDLE>(ive_instance->getHandle());
  if (m_handle_ == NULL) {
    LOGE("create buf handle should not be null\n");
    return CVI_FAILURE;
  }
  m_handle = m_handle_;
  LOGE("cannot create IVE image with another buffer: unsupported\n");
  return CVI_FAILURE;
}

int32_t HWIVEImage::create(IVEImpl *ive_instance) {
  auto m_handle_ = reinterpret_cast<IVE_HANDLE>(ive_instance->getHandle());
  if (m_handle_ == NULL) {
    LOGE("create handle should not be null\n");
    return CVI_FAILURE;
  }
  m_handle = m_handle_;
  LOGE("cannot create IVE image with another buffer: unsupported\n");
  return CVI_FAILURE;
}

int32_t HWIVEImage::free() {
  if (m_handle == NULL) {
    LOGE("free handle is null\n");
    return CVI_FAILURE;
  }
  return CVI_SYS_FreeI(m_handle, &ive_image);
}

int32_t HWIVEImage::write(const std::string &fname) {
#if defined(__CV190X__)
  // TPU IVE 未提供 CVI_IVE_WriteImg，写图仅用于调试，直接返回失败。
  (void)fname;
  LOGE("IVEImage::write is not supported on CV190X\n");
  return CVI_FAILURE;
#else
  return CVI_IVE_WriteImg(m_handle, fname.c_str(), &ive_image);
#endif
}

// int32_t HWIVEImage::toFrame(VIDEO_FRAME_INFO_S *frame, bool invertPackage) {
//   frame->stVFrame.u64PhyAddr[0] = ive_image.u64PhyAddr[0];
//   frame->stVFrame.u64PhyAddr[1] = ive_image.u64PhyAddr[1];
//   frame->stVFrame.u64PhyAddr[2] = ive_image.u64PhyAddr[2];

//   frame->stVFrame.pu8VirAddr[0] =
//       reinterpret_cast<uint8_t *>(ive_image.u64VirAddr[0]);
//   frame->stVFrame.pu8VirAddr[1] =
//       reinterpret_cast<uint8_t *>(ive_image.u64VirAddr[1]);
//   frame->stVFrame.pu8VirAddr[2] =
//       reinterpret_cast<uint8_t *>(ive_image.u64VirAddr[2]);

//   frame->stVFrame.u32Stride[0] = ive_image.u32Stride[0];
//   frame->stVFrame.u32Stride[1] = ive_image.u32Stride[1];
//   frame->stVFrame.u32Stride[2] = ive_image.u32Stride[2];

//   frame->stVFrame.u32Width = ive_image.u32Width;
//   frame->stVFrame.u32Height = ive_image.u32Height;
//   return CVI_SUCCESS;
// }

int32_t HWIVEImage::fromFrame(VIDEO_FRAME_INFO_S *frame) {
#if defined(__CV190X__)
  // TPU IVE 通过 CVI_IVE_VideoFrameInfo2Image 建立对 VIDEO_FRAME 的零拷贝引用；
  // 首次调用创建 tpu_block，之后按帧地址 ReInit。
  return CVI_IVE_VideoFrameInfo2Image(frame, &ive_image);
#else
  ive_image.u64PhyAddr[0] = frame->stVFrame.u64PhyAddr[0];
  ive_image.u64PhyAddr[1] = frame->stVFrame.u64PhyAddr[1];
  ive_image.u64PhyAddr[2] = frame->stVFrame.u64PhyAddr[2];

  ive_image.u64VirAddr[0] =
      reinterpret_cast<CVI_U64>(frame->stVFrame.pu8VirAddr[0]);
  ive_image.u64VirAddr[1] =
      reinterpret_cast<CVI_U64>(frame->stVFrame.pu8VirAddr[1]);
  ive_image.u64VirAddr[2] =
      reinterpret_cast<CVI_U64>(frame->stVFrame.pu8VirAddr[2]);

  ive_image.u32Stride[0] = frame->stVFrame.u32Stride[0];
  ive_image.u32Stride[1] = frame->stVFrame.u32Stride[1];
  ive_image.u32Stride[2] = frame->stVFrame.u32Stride[2];

  ive_image.u32Width = frame->stVFrame.u32Width;
  ive_image.u32Height = frame->stVFrame.u32Height;
  return CVI_SUCCESS;
#endif
}

CVI_U32 HWIVEImage::getHeight() { return IVE_IMG_HEIGHT(ive_image); }

CVI_U32 HWIVEImage::getWidth() { return IVE_IMG_WIDTH(ive_image); }

std::vector<CVI_U32> HWIVEImage::getStride() {
  return {IVE_IMG_STRIDE(ive_image, 0), IVE_IMG_STRIDE(ive_image, 1),
          IVE_IMG_STRIDE(ive_image, 2)};
}

std::vector<CVI_U8 *> HWIVEImage::getVAddr() {
  return {IVE_IMG_VADDR(ive_image, 0), IVE_IMG_VADDR(ive_image, 1),
          IVE_IMG_VADDR(ive_image, 2)};
}

std::vector<CVI_U64> HWIVEImage::getPAddr() {
  return std::vector<CVI_U64>(std::begin(ive_image.u64PhyAddr),
                              std::end(ive_image.u64PhyAddr));
}

ImageType HWIVEImage::getType() { return convert(ive_image.enType); }

ImageType HWIVEImage::convert(IVE_IMAGE_TYPE_E type) {
  switch (type) {
    case IVE_IMAGE_TYPE_U8C1:
      return U8C1;
    case IVE_IMAGE_TYPE_S8C1:
      return S8C1;
    case IVE_IMAGE_TYPE_YUV420SP:
      return YUV420SP;
    case IVE_IMAGE_TYPE_YUV422SP:
      return YUV422SP;
    case IVE_IMAGE_TYPE_YUV420P:
      return YUV420P;
    case IVE_IMAGE_TYPE_YUV422P:
      return YUV422P;
    case IVE_IMAGE_TYPE_S8C2_PACKAGE:
      return S8C2_PACKAGE;
    case IVE_IMAGE_TYPE_S8C2_PLANAR:
      return S8C2_PLANAR;
    case IVE_IMAGE_TYPE_S16C1:
      return S16C1;
    case IVE_IMAGE_TYPE_U16C1:

      return U16C1;
    case IVE_IMAGE_TYPE_U8C3_PACKAGE:
      return U8C3_PACKAGE;
    case IVE_IMAGE_TYPE_U8C3_PLANAR:
      return U8C3_PLANAR;
    case IVE_IMAGE_TYPE_S32C1:
      return S32C1;
    case IVE_IMAGE_TYPE_U32C1:
      return U32C1;
    case IVE_IMAGE_TYPE_S64C1:
      return S64C1;
    case IVE_IMAGE_TYPE_U64C1:
      return U64C1;
    case IVE_IMAGE_TYPE_BF16C1:
      return BF16C1;
    case IVE_IMAGE_TYPE_FP32C1:
      return FP32C1;
    default:
      return FP32C1;
  }
}

IVE_IMAGE_TYPE_E HWIVEImage::convert(ImageType type) {
  switch (type) {
    case U8C1:
      return IVE_IMAGE_TYPE_U8C1;
    case S8C1:
      return IVE_IMAGE_TYPE_S8C1;
    case YUV420SP:
      return IVE_IMAGE_TYPE_YUV420SP;
    case YUV422SP:
      return IVE_IMAGE_TYPE_YUV422SP;
    case YUV420P:
      return IVE_IMAGE_TYPE_YUV420P;
    case YUV422P:
      return IVE_IMAGE_TYPE_YUV422P;
    case S8C2_PACKAGE:
      return IVE_IMAGE_TYPE_S8C2_PACKAGE;
    case S8C2_PLANAR:
      return IVE_IMAGE_TYPE_S8C2_PLANAR;
    case S16C1:
      return IVE_IMAGE_TYPE_S16C1;
    case U16C1:
      return IVE_IMAGE_TYPE_U16C1;
    case U8C3_PACKAGE:
      return IVE_IMAGE_TYPE_U8C3_PACKAGE;
    case U8C3_PLANAR:
      return IVE_IMAGE_TYPE_U8C3_PLANAR;
    case S32C1:
      return IVE_IMAGE_TYPE_S32C1;
    case U32C1:
      return IVE_IMAGE_TYPE_U32C1;
    case S64C1:
      return IVE_IMAGE_TYPE_S64C1;
    case U64C1:
      return IVE_IMAGE_TYPE_U64C1;
    case BF16C1:
      return IVE_IMAGE_TYPE_BF16C1;
    case FP32C1:
      return IVE_IMAGE_TYPE_FP32C1;
    default:
      return IVE_IMAGE_TYPE_BUTT;
  }
}

IVEImpl *IVEImpl::create() { return new HWIVE; }

void *HWIVE::getHandle() { return m_handle; }

IVE_THRESH_MODE_E HWIVE::convert(ThreshMode mode) {
  switch (mode) {
    case BINARY:
      return IVE_THRESH_MODE_BINARY;
#if defined(__CV190X__)
    // TPU IVE 支持 BINARY / SLOPE，其余模式走 default。
    case SLOPE:
      return IVE_THRESH_MODE_SLOPE;
#else
    case TRUNC:
      return IVE_THRESH_MODE_TRUNC;
    case TO_MINVAL:
      return IVE_THRESH_MODE_TO_MINVAL;
    case MIN_MID_MAX:
      return IVE_THRESH_MODE_MIN_MID_MAX;
    case ORI_MID_MAX:
      return IVE_THRESH_MODE_ORI_MID_MAX;
    case MIN_MID_ORI:
      return IVE_THRESH_MODE_MIN_MID_ORI;
    case MIN_ORI_MAX:
      return IVE_THRESH_MODE_MIN_ORI_MAX;
    case ORI_MID_ORI:
      return IVE_THRESH_MODE_ORI_MID_ORI;
#endif
    default:
      return IVE_THRESH_MODE_BUTT;
  }
}

IVE_SUB_MODE_E HWIVE::convert(SubMode mode) {
  switch (mode) {
    case ABS:
      return IVE_SUB_MODE_ABS;
    case SHIFT:
      return IVE_SUB_MODE_SHIFT;
    default:
      return IVE_SUB_MODE_BUTT;
  }
}

IVE_DMA_MODE_E HWIVE::convert(DMAMode mode) {
  switch (mode) {
    case DIRECT_COPY:
      return IVE_DMA_MODE_DIRECT_COPY;
    case INTERVAL_COPY:
      return IVE_DMA_MODE_INTERVAL_COPY;
    case SET_3BYTE:
      return IVE_DMA_MODE_SET_3BYTE;
    case SET_8BYTE:
      return IVE_DMA_MODE_SET_8BYTE;
    default:
      return IVE_DMA_MODE_BUTT;
  }
}

struct IVE_HANDLE_CTX {
  int devfd;
  int used_time;
};

HWIVE::HWIVE() : m_handle(NULL) {}

int32_t HWIVE::init() {
  m_handle = CVI_IVE_CreateHandle();
#if defined(__CV190X__)
  return m_handle == NULL ? CVI_FAILURE : CVI_SUCCESS;
#else
  IVE_HANDLE_CTX *ctx = static_cast<IVE_HANDLE_CTX *>(m_handle);
  if (ctx->devfd == ERR_IVE_OPEN_FILE) {
    return CVI_FAILURE;
  }
  return CVI_SUCCESS;
#endif
}

int32_t HWIVE::destroy() { return CVI_IVE_DestroyHandle(m_handle); }

CVI_U32 HWIVE::getWidthAlign() { return LUMA_PHY_ALIGN; }

// int32_t HWIVE::fillConst(IVEImageImpl *pSrc, float value) {
//   IVE_IMAGE_S *pIVEImage = UNWRAP(pSrc);

//   // TODO: deal with different image type
//   //   for (uint32_t i = 0; i < 3; i++) {
//   uint8_t *pData = reinterpret_cast<uint8_t *>(pIVEImage->u64VirAddr[0]);
//   uint32_t size = pIVEImage->u32Stride[0] * pIVEImage->u32Height;
//   memset(pData, (uint8_t)value, size);
//   //   }

//   return CVI_SUCCESS;
// }

IVE_DATA_S convertFrom(IVE_IMAGE_S *image) {
  IVE_DATA_S data;
#if defined(__CV190X__)
  memset(&data, 0, sizeof(data));
  data.u32PhyAddr = static_cast<CVI_U32>(image->u64PhyAddr[0]);
  data.pu8VirAddr = IVE_IMG_VADDR(*image, 0);
  data.u16Stride = static_cast<CVI_U16>(IVE_IMG_STRIDE(*image, 0));
  data.u16Width = static_cast<CVI_U16>(IVE_IMG_WIDTH(*image));
  data.u16Height = static_cast<CVI_U16>(IVE_IMG_HEIGHT(*image));
  data.tpu_block = image->tpu_block;
#else
  data.u32Height = image->u32Height;
  data.u32Stride = image->u32Stride[0];
  data.u32Width = image->u32Width;
  data.u64PhyAddr = image->u64PhyAddr[0];
  data.u64VirAddr = image->u64VirAddr[0];
#endif
  return data;
}

int32_t HWIVE::dma(IVEImageImpl *pSrc, IVEImageImpl *pDst, DMAMode mode,
                   CVI_U64 u64Val, CVI_U8 u8HorSegSize, CVI_U8 u8ElemSize,
                   CVI_U8 u8VerSegRows) {
  // TODO: deal with different format of image
  IVE_DMA_CTRL_S ctrl;
  ctrl.enMode = convert(mode);
  ctrl.u64Val = u64Val;
  ctrl.u8HorSegSize = u8HorSegSize;
  ctrl.u8ElemSize = u8ElemSize;
  ctrl.u8VerSegRows = u8VerSegRows;

  if (ctrl.enMode == IVE_DMA_MODE_BUTT) {
    LOGE("Unsupported DMA mode: %d\n", mode);
    return CVI_FAILURE;
  }

  if (pSrc->getType() != ImageType::U8C1 &&
      pDst->getType() != ImageType::U8C1) {
    LOGE("Fail to perform DMA: Unsupported format=%d", pSrc->getType());
    return CVI_FAILURE;
  }

#if defined(__CV190X__)
  // TPU IVE 的 CVI_IVE_DMA 直接接收 IVE_IMAGE_S。
  return CVI_IVE_DMA(m_handle, UNWRAP(pSrc), UNWRAP(pDst), &ctrl, false);
#else
  IVE_DATA_S src_data = convertFrom(UNWRAP(pSrc));
  IVE_DATA_S dst_data = convertFrom(UNWRAP(pDst));

  return CVI_IVE_DMA(m_handle, &src_data, &dst_data, &ctrl, false);
#endif
}

// int32_t HWIVE::sub(IVEImageImpl *pSrc1, IVEImageImpl *pSrc2, IVEImageImpl
// *pDst,
//                    SubMode mode) {
//   IVE_SUB_CTRL_S ctrl;
//   ctrl.enMode = convert(mode);

//   if (ctrl.enMode == IVE_SUB_MODE_BUTT) {
//     LOGE("Unsupported Sub mode: %d\n", mode);
//     return CVI_FAILURE;
//   }
//   return CVI_IVE_Sub(m_handle, UNWRAP(pSrc1), UNWRAP(pSrc2), UNWRAP(pDst),
//                      &ctrl, false);
// }

// int32_t HWIVE::andImage(IVEImageImpl *pSrc1, IVEImageImpl *pSrc2,
//                         IVEImageImpl *pDst) {
//   return CVI_IVE_And(m_handle, UNWRAP(pSrc1), UNWRAP(pSrc2), UNWRAP(pDst),
//                      false);
// }

// int32_t HWIVE::orImage(IVEImageImpl *pSrc1, IVEImageImpl *pSrc2,
//                        IVEImageImpl *pDst) {
//   return CVI_IVE_Or(m_handle, UNWRAP(pSrc1), UNWRAP(pSrc2), UNWRAP(pDst),
//                     false);
// }

// int32_t HWIVE::erode(IVEImageImpl *pSrc1, IVEImageImpl *pDst,
//                      const std::vector<int32_t> &mask) {
//   IVE_ERODE_CTRL_S ctrl;
//   std::copy(mask.begin(), mask.end(), ctrl.au8Mask);
//   return CVI_IVE_Erode(m_handle, UNWRAP(pSrc1), UNWRAP(pDst), &ctrl, false);
// }

// int32_t HWIVE::dilate(IVEImageImpl *pSrc1, IVEImageImpl *pDst,
//                       const std::vector<int32_t> &mask) {
//   IVE_DILATE_CTRL_S ctrl;
//   std::copy(mask.begin(), mask.end(), ctrl.au8Mask);
//   return CVI_IVE_Dilate(m_handle, UNWRAP(pSrc1), UNWRAP(pDst), &ctrl, false);
// }

// int32_t HWIVE::add(IVEImageImpl *pSrc1, IVEImageImpl *pSrc2, IVEImageImpl
// *pDst,
//                    float alpha, float beta) {
//   IVE_ADD_CTRL_S ctrl;
//   ctrl.u0q16X = alpha * std::numeric_limits<unsigned short>::max();
//   ctrl.u0q16Y = beta * std::numeric_limits<unsigned short>::max();
//   return CVI_IVE_Add(m_handle, UNWRAP(pSrc1), UNWRAP(pSrc2), UNWRAP(pDst),
//                      &ctrl, false);
// }

// int32_t HWIVE::add(IVEImageImpl *pSrc1, IVEImageImpl *pSrc2, IVEImageImpl
// *pDst,
//                    unsigned short alpha, unsigned short beta) {
//   IVE_ADD_CTRL_S ctrl;
//   ctrl.u0q16X = alpha;
//   ctrl.u0q16Y = beta;
//   return CVI_IVE_Add(m_handle, UNWRAP(pSrc1), UNWRAP(pSrc2), UNWRAP(pDst),
//                      &ctrl, false);
// }

// int32_t HWIVE::roi(IVEImageImpl *pSrc, IVEImageImpl *pDst, uint32_t x1,
//                    uint32_t x2, uint32_t y1, uint32_t y2) {
//   IVE_IMAGE_S *pIVESrc = UNWRAP(pSrc);
//   IVE_IMAGE_S *pIVEDst = UNWRAP(pDst);
//   uint32_t roi_height = y2 - y1;
//   uint32_t roi_width = x2 - x1;
//   pIVEDst->u32Height = roi_height;
//   pIVEDst->u32Width = roi_width;
//   pIVEDst->u32Stride[0] = pIVESrc->u32Stride[0];
//   pIVEDst->u32Stride[1] = pIVESrc->u32Stride[1];
//   pIVEDst->u32Stride[2] = pIVESrc->u32Stride[2];

//   pIVEDst->u64VirAddr[0] =
//       pIVESrc->u64VirAddr[0] + x1 + (y1 * pIVESrc->u32Stride[0]);
//   pIVEDst->u64VirAddr[1] =
//       pIVESrc->u64VirAddr[1] + x1 + (y1 * pIVESrc->u32Stride[1]);
//   pIVEDst->u64VirAddr[2] =
//       pIVESrc->u64VirAddr[2] + x1 + (y1 * pIVESrc->u32Stride[2]);

//   pIVEDst->u64PhyAddr[0] =
//       pIVESrc->u64PhyAddr[0] + x1 + (y1 * pIVESrc->u32Stride[0]);
//   pIVEDst->u64PhyAddr[1] =
//       pIVESrc->u64PhyAddr[1] + x1 + (y1 * pIVESrc->u32Stride[0]);
//   pIVEDst->u64PhyAddr[2] =
//       pIVESrc->u64PhyAddr[2] + x1 + (y1 * pIVESrc->u32Stride[0]);
//   pIVEDst->u32Reserved = pIVESrc->u32Reserved;
//   pIVEDst->enType = pIVESrc->enType;
//   return CVI_SUCCESS;
// }

// int32_t HWIVE::thresh(IVEImageImpl *pSrc, IVEImageImpl *pDst, ThreshMode
// mode,
//                       CVI_U8 u8LowThr, CVI_U8 u8HighThr, CVI_U8 u8MinVal,
//                       CVI_U8 u8MidVal, CVI_U8 u8MaxVal) {
//   IVE_THRESH_CTRL_S ctrl;
//   ctrl.enMode = convert(mode);
//   ctrl.u8MinVal = u8MinVal;
//   ctrl.u8MaxVal = u8MaxVal;
//   ctrl.u8LowThr = u8LowThr;
//   ctrl.u8MidVal = u8MidVal;
//   ctrl.u8HighThr = u8HighThr;

//   if (ctrl.enMode == IVE_THRESH_MODE_BUTT) {
//     LOGE("Unsupported Thresh mode: %d\n", mode);
//     return CVI_FAILURE;
//   }

//   return CVI_IVE_Thresh(m_handle, UNWRAP(pSrc), UNWRAP(pDst), &ctrl, false);
// }

int32_t HWIVE::resize(IVEImageImpl *pSrc, IVEImageImpl *pDst) {
#if defined(__CV190X__)
  // TPU IVE 提供 CVI_IVE_Resize（CPU 缩放实现），用于把输入帧降到工作分辨率。
  IVE_RESIZE_CTRL_S ctrl;
  memset(&ctrl, 0, sizeof(ctrl));
  return CVI_IVE_Resize(m_handle, UNWRAP(pSrc), UNWRAP(pDst), &ctrl, false);
#else
  (void)pSrc;
  (void)pDst;
  LOGE("IVE resize is not supported on this platform\n");
  return CVI_FAILURE;
#endif
}

int32_t HWIVE::frameDiff(IVEImageImpl *pSrc1, IVEImageImpl *pSrc2,
                         IVEImageImpl *pDst, CVI_U8 threshold) {
#if defined(__CV190X__)
  // TPU IVE 没有一体的 FrameDiffMotion 算子，用 Sub(ABS) + Thresh(BINARY)
  // 等价实现：
  //   dst = |src1 - src2|，再按 threshold 二值化为 0/255。
  IVE_SUB_CTRL_S sub_ctrl;
  memset(&sub_ctrl, 0, sizeof(sub_ctrl));
  sub_ctrl.enMode = IVE_SUB_MODE_ABS;
  int32_t ret = CVI_IVE_Sub(m_handle, UNWRAP(pSrc1), UNWRAP(pSrc2),
                            UNWRAP(pDst), &sub_ctrl, false);
  if (ret != CVI_SUCCESS) {
    LOGE("CVI_IVE_Sub failed: %d\n", ret);
    return ret;
  }

  IVE_THRESH_CTRL_S thresh_ctrl;
  memset(&thresh_ctrl, 0, sizeof(thresh_ctrl));
  thresh_ctrl.enMode = IVE_THRESH_MODE_BINARY;
  thresh_ctrl.u8MinVal = 0;
  thresh_ctrl.u8MaxVal = 255;
  thresh_ctrl.u8LowThr = threshold;
  ret =
      CVI_IVE_Thresh(m_handle, UNWRAP(pDst), UNWRAP(pDst), &thresh_ctrl, false);
  if (ret != CVI_SUCCESS) {
    LOGE("CVI_IVE_Thresh failed: %d\n", ret);
  }
  return ret;
#else
  IVE_FRAME_DIFF_MOTION_CTRL_S ctrl = {
      .enSubMode = IVE_SUB_MODE_ABS,
      .enThrMode = IVE_THRESH_MODE_BINARY,
      .u8ThrLow = threshold,
      .u8ThrHigh = 0,
      .u8ThrMinVal = 0,
      .u8ThrMidVal = 0,
      .u8ThrMaxVal = 255,
      .au8ErodeMask = {0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 1, 1,
                       1, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0},
      .au8DilateMask = {0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 1, 1,
                        1, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0},
  };

  return CVI_IVE_FrameDiffMotion(m_handle, UNWRAP(pSrc1), UNWRAP(pSrc2),
                                 UNWRAP(pDst), &ctrl, false);
#endif
}

#if defined(__CV190X__)
// TPU IVE 的 Erode/Dilate 靠卷积饱和把结果变成 0/255；CV190X 上的饱和行为与之
// 不同（实测输出会落在中间值），因此这里统一再串一次二值化，保证交给 CCL 的
// 一定是 0/255 的二值图。
static int32_t binarizeImage(IVE_HANDLE handle, IVE_IMAGE_S *img,
                             CVI_U8 low_thr) {
  IVE_THRESH_CTRL_S ctrl;
  memset(&ctrl, 0, sizeof(ctrl));
  ctrl.enMode = IVE_THRESH_MODE_BINARY;
  ctrl.u8LowThr = low_thr;
  ctrl.u8MinVal = 0;
  ctrl.u8MaxVal = 255;
  int32_t ret = CVI_IVE_Thresh(handle, img, img, &ctrl, false);
  if (ret != CVI_SUCCESS) {
    LOGE("binarize after morph failed: %d\n", ret);
  }
  return ret;
}

static void fillMorphMask(CVI_U8 *dst, size_t dst_size,
                          const std::vector<int32_t> &mask) {
  memset(dst, 0, dst_size);
  size_t n = mask.size() < dst_size ? mask.size() : dst_size;
  for (size_t i = 0; i < n; i++) {
    dst[i] = static_cast<CVI_U8>(mask[i] != 0 ? 1 : 0);
  }
}

#endif

int32_t HWIVE::erode(IVEImageImpl *pSrc, IVEImageImpl *pDst,
                     const std::vector<int32_t> &mask) {
#if defined(__CV190X__)
  IVE_ERODE_CTRL_S ctrl;
  memset(&ctrl, 0, sizeof(ctrl));
  fillMorphMask(ctrl.au8Mask, sizeof(ctrl.au8Mask), mask);
  int32_t ret =
      CVI_IVE_Erode(m_handle, UNWRAP(pSrc), UNWRAP(pDst), &ctrl, false);
  if (ret != CVI_SUCCESS) {
    LOGE("CVI_IVE_Erode failed: %d\n", ret);
    return ret;
  }
  // 腐蚀后有效值只有"全白"一种，把中间值一并压成 0
  return binarizeImage(m_handle, UNWRAP(pDst), 200);
#else
  (void)pSrc;
  (void)pDst;
  (void)mask;
  LOGE("IVE erode is not supported on this platform\n");
  return CVI_FAILURE;
#endif
}

int32_t HWIVE::dilate(IVEImageImpl *pSrc, IVEImageImpl *pDst,
                      const std::vector<int32_t> &mask) {
#if defined(__CV190X__)
  IVE_DILATE_CTRL_S ctrl;
  memset(&ctrl, 0, sizeof(ctrl));
  fillMorphMask(ctrl.au8Mask, sizeof(ctrl.au8Mask), mask);
  int32_t ret =
      CVI_IVE_Dilate(m_handle, UNWRAP(pSrc), UNWRAP(pDst), &ctrl, false);
  if (ret != CVI_SUCCESS) {
    LOGE("CVI_IVE_Dilate failed: %d\n", ret);
    return ret;
  }
  // 膨胀后任何非零都应视作前景
  return binarizeImage(m_handle, UNWRAP(pDst), 1);
#else
  (void)pSrc;
  (void)pDst;
  (void)mask;
  LOGE("IVE dilate is not supported on this platform\n");
  return CVI_FAILURE;
#endif
}

}  // namespace ive
