#ifndef __MORPH_CPU_HPP__
#define __MORPH_CPU_HPP__

#include <stddef.h>
#include <stdint.h>

namespace md_morph {

// 5x5 十字结构元，与硬件 IVE FrameDiffMotion 的默认掩码一致：
//   0 0 1 0 0
//   0 0 1 0 0
//   1 1 1 1 1
//   0 0 1 0 0
//   0 0 1 0 0
//
// 边界处理与 OpenCV 默认值一致：腐蚀时越界视为 255（不收缩），
// 膨胀时越界视为 0（不外扩）。
//
// 实现上把图像分成"内区"和"边框"两部分：内区(x>=2 且 x<w-2 且 y>=2 且
// y<h-2)没有越界判断，直接展开 9 个采样点；边框只占很少像素，单独走带判断
// 的分支。src 与 dst 必须是不同缓冲区。

// 十字的 9 个采样点偏移：横排 5 个 + 竖排 4 个
static const int kDx[9] = {-2, -1, 0, 1, 2, 0, 0, 0, 0};
static const int kDy[9] = {0, 0, 0, 0, 0, -2, -1, 1, 2};

inline void erodeCross5x5(const uint8_t *src, uint8_t *dst, int w, int h,
                          int stride) {
  for (int y = 0; y < h; ++y) {
    const uint8_t *s = src + static_cast<size_t>(y) * stride;
    uint8_t *d = dst + static_cast<size_t>(y) * stride;
    const bool inner_row = (y >= 2) && (y < h - 2);
    for (int x = 0; x < w; ++x) {
      uint8_t v;
      if (inner_row && x >= 2 && x < w - 2) {
        v = s[x];
        if (s[x - 2] < v) v = s[x - 2];
        if (s[x - 1] < v) v = s[x - 1];
        if (s[x + 1] < v) v = s[x + 1];
        if (s[x + 2] < v) v = s[x + 2];
        const uint8_t *up1 = s - stride;
        const uint8_t *up2 = s - 2 * stride;
        const uint8_t *dn1 = s + stride;
        const uint8_t *dn2 = s + 2 * stride;
        if (up1[x] < v) v = up1[x];
        if (up2[x] < v) v = up2[x];
        if (dn1[x] < v) v = dn1[x];
        if (dn2[x] < v) v = dn2[x];
      } else {
        v = 255;
        for (int k = 0; k < 9; ++k) {
          int nx = x + kDx[k];
          int ny = y + kDy[k];
          if (nx < 0 || nx >= w || ny < 0 || ny >= h) {
            continue;  // 腐蚀：越界视为 255，不影响取小
          }
          uint8_t sv = src[static_cast<size_t>(ny) * stride + nx];
          if (sv < v) v = sv;
        }
      }
      d[x] = v;
    }
  }
}

inline void dilateCross5x5(const uint8_t *src, uint8_t *dst, int w, int h,
                           int stride) {
  for (int y = 0; y < h; ++y) {
    const uint8_t *s = src + static_cast<size_t>(y) * stride;
    uint8_t *d = dst + static_cast<size_t>(y) * stride;
    const bool inner_row = (y >= 2) && (y < h - 2);
    for (int x = 0; x < w; ++x) {
      uint8_t v;
      if (inner_row && x >= 2 && x < w - 2) {
        v = s[x];
        if (s[x - 2] > v) v = s[x - 2];
        if (s[x - 1] > v) v = s[x - 1];
        if (s[x + 1] > v) v = s[x + 1];
        if (s[x + 2] > v) v = s[x + 2];
        const uint8_t *up1 = s - stride;
        const uint8_t *up2 = s - 2 * stride;
        const uint8_t *dn1 = s + stride;
        const uint8_t *dn2 = s + 2 * stride;
        if (up1[x] > v) v = up1[x];
        if (up2[x] > v) v = up2[x];
        if (dn1[x] > v) v = dn1[x];
        if (dn2[x] > v) v = dn2[x];
      } else {
        v = 0;
        for (int k = 0; k < 9; ++k) {
          int nx = x + kDx[k];
          int ny = y + kDy[k];
          if (nx < 0 || nx >= w || ny < 0 || ny >= h) {
            continue;  // 膨胀：越界视为 0，不影响取大
          }
          uint8_t sv = src[static_cast<size_t>(ny) * stride + nx];
          if (sv > v) v = sv;
        }
      }
      d[x] = v;
    }
  }
}

// 开运算 = 先腐蚀后膨胀，原地写回 img；scratch 为同尺寸临时区
inline void openCross5x5(uint8_t *img, uint8_t *scratch, int w, int h,
                         int stride) {
  erodeCross5x5(img, scratch, w, h, stride);
  dilateCross5x5(scratch, img, w, h, stride);
}

}  // namespace md_morph

#endif  // __MORPH_CPU_HPP__
