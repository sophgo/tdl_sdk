#include <getopt.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/select.h>
#include <sys/time.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>

#include <pthread.h>
#if !defined(__BM168X__)
#include "cvi_comm_video.h"
#endif
#include "meta_visualize.h"
#include "pthread_utils.h"
#include "sample_utils.h"
#include "tdl_sdk.h"

#if !defined(__BM168X__)
#define ENABLE_RTSP
#endif

#define VI_WIDTH 960
#define VI_HEIGHT 540
#define APP_FRAME_BUFFER_SIZE 10

static volatile bool to_exit = false;
static ImageQueue image_queue;

static const char *emotionStr[] = {"Anger",   "Disgust", "Fear",    "Happy",
                                   "Neutral", "Sad",     "Surprise"};
static const int emotionStrSize = sizeof(emotionStr) / sizeof(emotionStr[0]);

typedef struct {
  TDLHandle tdl_handle;
  int vi_chn;
  uint8_t channel_size;
  char **channel_names;
} SEND_FRAME_THREAD_ARG_S;

typedef struct {
  int vi_chn;
  TDLHandle tdl_handle;
  uint8_t channel_size;
  char **channel_names;
} RUN_TDL_THREAD_ARG_S;

void print_usage(const char *prog_name) {
  printf("Usage:\n");
  printf("  %s -c <config_file> [-v <vi_chn>]\n", prog_name);
  printf("Options:\n");
  printf("  -c, --config_file : json config file\n");
  printf("  -v, --vi_chn      : optional, default 0\n");
}

void *send_frame_thread(void *args) {
  printf("Enter send frame thread\n");
  SEND_FRAME_THREAD_ARG_S *pstArgs = (SEND_FRAME_THREAD_ARG_S *)args;

  uint64_t *channel_frame_id = malloc(pstArgs->channel_size * sizeof(uint64_t));
  if (pstArgs->channel_size > 0 && channel_frame_id == NULL) {
    printf("malloc channel_frame_id failed\n");
    to_exit = true;
    ExitQueue(&image_queue);
    return NULL;
  }
  if (channel_frame_id && pstArgs->channel_size > 0) {
    memset(channel_frame_id, 0, pstArgs->channel_size * sizeof(uint64_t));
  }

  while (to_exit == false) {
    // 检查键盘输入
    fd_set rfds;
    struct timeval tv = {0, 0};
    FD_ZERO(&rfds);
    FD_SET(STDIN_FILENO, &rfds);
    int key_pressed = select(STDIN_FILENO + 1, &rfds, NULL, NULL, &tv);
    if (key_pressed > 0 && FD_ISSET(STDIN_FILENO, &rfds)) {
      to_exit = true;
      ExitQueue(&image_queue);
      break;
    }

    for (size_t i = 0; i < pstArgs->channel_size; i++) {
      TDLImage image = NULL;

      if (Image_GetQueueSize(&image_queue) == 0) {
        image = GetCameraFrame(pstArgs->tdl_handle, pstArgs->vi_chn);
      } else {
        usleep(10000);
        continue;
      }
      if (image == NULL) {
        printf("GetCameraFrame falied\n");
        continue;
      }

      channel_frame_id[i] += 1;

      int ret =
          TDL_APP_SetFrame(pstArgs->tdl_handle, pstArgs->channel_names[i],
                           image, channel_frame_id[i], APP_FRAME_BUFFER_SIZE);
      if (ret != 0) {
        printf("TDL_APP_SetFrame failed with %d\n", ret);
        ReleaseCameraFrame(pstArgs->tdl_handle, pstArgs->vi_chn);
        TDL_DestroyImage(image);
        continue;
      }

      ret = Image_Enqueue(&image_queue, image);
      if (ret != 0) {
        printf("Image_Enqueue falied\n");
        ReleaseCameraFrame(pstArgs->tdl_handle, pstArgs->vi_chn);
        TDL_DestroyImage(image);
        continue;
      }
    }
  }

  free(channel_frame_id);
  return NULL;
}

void draw_face_emotion(TDLFace *face_meta, VIDEO_FRAME_INFO_S *frame) {
  TDLBrush rect_brush = {0};
  rect_brush.size = 3;
  rect_brush.color.r = 0;
  rect_brush.color.g = 255;
  rect_brush.color.b = 0;
  DrawFaceRect(face_meta, frame, false, rect_brush);

  TDLBrush text_brush = {0};
  text_brush.size = 1;
  text_brush.color.r = 0;
  text_brush.color.g = 255;
  text_brush.color.b = 0;

  for (uint32_t i = 0; i < face_meta->size; i++) {
    TDLFaceInfo *face_info = &face_meta->info[i];
    if (face_info->emotion >= emotionStrSize) {
      continue;  // 0xFF 表示本帧没有表情结果
    }
    char text[64] = {0};
    snprintf(text, sizeof(text), "%s", emotionStr[face_info->emotion]);

    int tx = (int)face_info->box.x1;
    int ty = (int)face_info->box.y1 - 8;
    if (ty < 12) {
      ty = (int)face_info->box.y1 + 18;
    }
    ObjectWriteText(text, tx, ty, frame, text_brush);
  }
}

void *run_tdl_thread(void *args) {
  RUN_TDL_THREAD_ARG_S *pstArgs = (RUN_TDL_THREAD_ARG_S *)args;

  uint64_t counter = 0;
  uint64_t last_counter = 0;
  uint32_t last_time_ms = 0;
  struct timeval start_tv;
  gettimeofday(&start_tv, NULL);
  last_time_ms = start_tv.tv_sec * 1000 + start_tv.tv_usec / 1000;

#ifdef ENABLE_RTSP
  VIDEO_FRAME_INFO_S *frame = NULL;
  RtspContext rtsp_context = {0};
  rtsp_context.chn = 0;
  rtsp_context.pay_load_type = PT_H264;
  rtsp_context.frame_width = VI_WIDTH;
  rtsp_context.frame_height = VI_HEIGHT;
#endif

  while (to_exit == false) {
    for (size_t i = 0; i < pstArgs->channel_size; i++) {
      TDLCaptureInfo capture_info = {0};

      counter++;
      int frm_diff = counter - last_counter;
      if (frm_diff > 30) {
        struct timeval cur_tv;
        gettimeofday(&cur_tv, NULL);
        uint32_t cur_ts_ms = cur_tv.tv_sec * 1000 + cur_tv.tv_usec / 1000;
        float infer_time = (float)(cur_ts_ms - last_time_ms) / frm_diff;
        float fps = 1000.0 / infer_time;

        last_time_ms = cur_ts_ms;
        last_counter = counter;
        printf(
            "+++++++++++++++++++++++++++++++++++ frame:%d, infer time:%.2f, "
            "fps:%.2f\n",
            (int)counter, infer_time, fps);
      }

      int ret = TDL_APP_Capture(pstArgs->tdl_handle, pstArgs->channel_names[i],
                                &capture_info);
      if (ret == 1) {
        usleep(1000);
        continue;
      } else if (ret == 2) {
        to_exit = true;
        ExitQueue(&image_queue);
        break;
      } else if (ret != 0) {
        printf("TDL_APP_Capture failed with %#x!\n", ret);
        TDL_ReleaseCaptureInfo(&capture_info);
        ReleaseCameraFrame(pstArgs->tdl_handle, pstArgs->vi_chn);
        TDLImage img = Image_Dequeue(&image_queue);
        if (img) {
          TDL_DestroyImage(img);
        }
        to_exit = true;
        ExitQueue(&image_queue);
        return NULL;
      }

      for (uint32_t j = 0; j < capture_info.face_meta.size; j++) {
        TDLFaceInfo *face_info = &capture_info.face_meta.info[j];
        const char *emotion = "Unknown";
        if (face_info->emotion < emotionStrSize) {
          emotion = emotionStr[face_info->emotion];
        }
        printf("face[%d]: track_id:%" PRIu64 ", emotion:%s\n", j,
               face_info->track_id, emotion);
      }

#ifdef ENABLE_RTSP
      TDLImage image = capture_info.image;
      if (image != NULL) {
        TDL_WrapImage(image, &frame);
        draw_face_emotion(&capture_info.face_meta, frame);

        ret = SendFrameRTSP(frame, &rtsp_context);
        if (ret != 0) {
          printf("SendFrameRTSP failed with %#x!\n", ret);
        }
      }
#endif

      TDL_ReleaseCaptureInfo(&capture_info);
      ReleaseCameraFrame(pstArgs->tdl_handle, pstArgs->vi_chn);
      TDLImage img = Image_Dequeue(&image_queue);
      if (img) {
        TDL_DestroyImage(img);
      }
    }

    if (to_exit) {
      break;
    }
  }

  return NULL;
}

int main(int argc, char *argv[]) {
  char *config_file = NULL;
  char *vi_chn = NULL;
  int chn = 0;
  bool termios_changed = false;
  TDLHandle tdl_handle = NULL;

  struct option long_options[] = {
      {"config_file", required_argument, 0, 'c'},
      {"vi_chn", required_argument, 0, 'v'},
      {"help", no_argument, 0, 'h'},
  };

  int opt;
  while ((opt = getopt_long(argc, argv, "c:v:h", long_options, NULL)) != -1) {
    switch (opt) {
      case 'c':
        config_file = optarg;
        break;
      case 'v':
        vi_chn = optarg;
        break;
      case 'h':
        print_usage(argv[0]);
        return 0;
      default:
        print_usage(argv[0]);
        return -1;
    }
  }

  if (!config_file) {
    fprintf(stderr, "Error: config_file are required\n");
    print_usage(argv[0]);
    return -1;
  }
  if (access(config_file, R_OK) != 0) {
    fprintf(stderr, "Error: config file not found: %s\n", config_file);
    fprintf(stderr,
            "Hint: the installed config lives in ./config/, try "
            "-c config/face_emotion_app_vi.json\n");
    return -1;
  }
  if (vi_chn) {
    chn = atoi(vi_chn);
  }

  printf("Running with:\n");
  printf("  config_file: %s\n", config_file);
  printf("  vi_chn:      %d\n", chn);

  int ret = 0;
  InitQueue(&image_queue);

  tdl_handle = TDL_CreateHandle(0);
  if (tdl_handle == NULL) {
    ret = -1;
    printf("TDL_CreateHandle failed\n");
    goto exit0;
  }

  char **channel_names = NULL;
  uint8_t channel_size = 0;

  ret = InitCamera(tdl_handle, VI_WIDTH, VI_HEIGHT, IMAGE_YUV420SP_UV, 3);
  if (ret != 0) {
    printf("InitCamera %#x!\n", ret);
    goto exit0;
  }

  ret = TDL_APP_Init(tdl_handle, "face_pet_capture", config_file,
                     &channel_names, &channel_size, false);
  if (ret != 0) {
    printf("TDL_APP_Init failed with %#x!\n", ret);
    goto exit1;
  }

  // 设置终端为非规范模式
  struct termios oldt, newt;
  tcgetattr(STDIN_FILENO, &oldt);
  newt = oldt;
  newt.c_lflag &= ~(ICANON | ECHO);
  tcsetattr(STDIN_FILENO, TCSANOW, &newt);
  termios_changed = true;

  printf("按任意键退出...\n");

  pthread_t stFrameThread, stTDLThread;
  bool frame_thread_created = false;
  bool tdl_thread_created = false;

  SEND_FRAME_THREAD_ARG_S frame_args = {.tdl_handle = tdl_handle,
                                        .vi_chn = chn,
                                        .channel_size = channel_size,
                                        .channel_names = channel_names};

  RUN_TDL_THREAD_ARG_S tdl_args = {.tdl_handle = tdl_handle,
                                   .vi_chn = chn,
                                   .channel_size = channel_size,
                                   .channel_names = channel_names};

  ret = pthread_create(&stFrameThread, NULL, send_frame_thread, &frame_args);
  if (ret != 0) {
    printf("pthread_create send_frame_thread failed with %d\n", ret);
    goto exit2;
  }
  frame_thread_created = true;

  ret = pthread_create(&stTDLThread, NULL, run_tdl_thread, &tdl_args);
  if (ret != 0) {
    printf("pthread_create run_tdl_thread failed with %d\n", ret);
    to_exit = true;
    ExitQueue(&image_queue);
    goto exit2;
  }
  tdl_thread_created = true;

exit2:
  if (frame_thread_created) {
    pthread_join(stFrameThread, NULL);
  }
  if (tdl_thread_created) {
    pthread_join(stTDLThread, NULL);
  }
  if (termios_changed) {
    tcsetattr(STDIN_FILENO, TCSANOW, &oldt);
  }

exit1:
  for (int i = 0; i < channel_size; i++) {
    free(channel_names[i]);
  }
  free(channel_names);

exit0:
  DestroyQueue(&image_queue);
  if (tdl_handle) {
    DestoryCamera(tdl_handle);
    TDL_DestroyHandle(tdl_handle);
  }

  return ret;
}
