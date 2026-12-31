#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <sys/select.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <cvi_audio.h>
#include <cvi_comm_vpss.h>
#include <pthread.h>

#include <audio/speaker_library.hpp>
#include "audio_classification/fsmn_vad.hpp"
#include "audio_classification/speaker_recognition.hpp"
#include "model/base_model.hpp"
#include "tdl_model_factory.hpp"
#include "utils/tdl_log.hpp"

// ============================================================
// 音频缓冲 / WAV 读取
// ============================================================
static const int SAMPLE_RATE = 16000;
static const int FRAME_SAMPLES = 16000;
static const int FRAME_BYTES = FRAME_SAMPLES * 2;
// 指令模型输入张量为 126x40，hop=128、窗长 1024、center 补零：
// frames = 1 + (len + 2*512 - 1024)/128 = len/128，故 len = 126*128 = 16128。
// 多喂会越过模型输入张量缓冲区（已复现 segfault），少喂会剩一帧脏数据。
// AudioClassification 对 width=126/hop=128 的模型按 8k/2s 处理（见
// onModelOpened），mel 帧数 = 1 + data_len/128 = 126 要求 data_len = 16000，
// 即 16000 个 8k 采样点（对应 16k 音频 32000 点）
static const int CMD_SAMPLES = 16000;
static const float CMD_THRESHOLD = 0.5f;  // 指令触发（识别/开始录入）
static const float CMD_ENROLL_THRESHOLD = 0.3f;  // 录入样本：只需确认说了指令

struct WavHeader {
  char riff[4];
  uint32_t file_size;
  char wave[4];
  char fmt[4];
  uint32_t fmt_size;
  uint16_t audio_format;
  uint16_t channels;
  uint32_t sample_rate;
  uint32_t byte_rate;
  uint16_t block_align;
  uint16_t bits_per_sample;
  char data[4];
  uint32_t data_size;
};

static bool readWavPcm(const std::string &path, std::vector<float> &pcm) {
  std::ifstream f(path, std::ios::binary);
  if (!f.is_open()) return false;
  WavHeader h;
  f.read(reinterpret_cast<char *>(&h), sizeof(h));
  if (std::string(h.riff, 4) != "RIFF") return false;
  if (h.fmt_size > 16) {
    f.seekg(sizeof(WavHeader) + h.fmt_size - 16, std::ios::beg);
    char id[4];
    uint32_t sz;
    while (f.read(id, 4)) {
      f.read(reinterpret_cast<char *>(&sz), 4);
      if (std::string(id, 4) == "data") {
        h.data_size = sz;
        break;
      }
      f.seekg(sz, std::ios::cur);
    }
  }
  int n = h.data_size / (h.bits_per_sample / 8);
  std::vector<int16_t> raw(n);
  f.read(reinterpret_cast<char *>(raw.data()), h.data_size);
  pcm.resize(n);
  for (int i = 0; i < n; i++) pcm[i] = raw[i] / 32768.0f;
  return true;
}

// ============================================================
// Ping-Pong 缓冲
// ============================================================
struct PingPong {
  uint8_t buf[2][FRAME_BYTES];
  int ready[2] = {0, 0};
  int is_final[2] = {0, 0};
  int write_idx = 0;
  std::mutex mtx;
  std::condition_variable cv;
};

// ============================================================
// 模型封装
// ============================================================
struct Pipeline {
  std::shared_ptr<BaseModel> vad_model;
  std::shared_ptr<BaseModel> speaker_model;
  std::shared_ptr<BaseModel> cmd_model;

  // 返回指令名（无则空串）与置信度
  std::pair<std::string, float> recognizeCommand(const std::vector<float> &pcm,
                                                 float threshold);
  int last_cmd_id = -1;
  // 返回 embedding（已转 float）
  std::vector<float> extractEmbedding(const std::vector<float> &pcm);
  static std::vector<float> featureToFloat(
      const std::shared_ptr<ModelOutputInfo> &info);
};

static std::shared_ptr<BaseImage> pcmToImage(const std::vector<float> &pcm,
                                             int max_samples) {
  int n = static_cast<int>(std::min<size_t>(pcm.size(), max_samples));
  auto img = ImageFactory::createImage(max_samples * 2, 1, ImageFormat::GRAY,
                                       TDLDataType::UINT8, true);
  memset(img->getVirtualAddress()[0], 0, max_samples * 2);
  int16_t *raw = reinterpret_cast<int16_t *>(img->getVirtualAddress()[0]);
  for (int i = 0; i < n; i++) {
    float v = std::max(-1.0f, std::min(1.0f, pcm[i]));
    raw[i] = static_cast<int16_t>(v * 32767.0f);
  }
  return img;
}

std::pair<std::string, float> Pipeline::recognizeCommand(
    const std::vector<float> &pcm16k, float threshold) {
  // 指令模型训练采样率为 8k，先 2 倍降采样（均值滤波）
  std::vector<float> pcm(pcm16k.size() / 2);
  for (size_t i = 0; i < pcm.size(); i++) {
    pcm[i] = 0.5f * (pcm16k[2 * i] + pcm16k[2 * i + 1]);
  }
  // 指令可能在段内任意位置：2s 窗口按 0.5s 步长滑动，取指令概率最高的窗口
  std::vector<size_t> offsets;
  if (pcm.size() <= static_cast<size_t>(CMD_SAMPLES)) {
    offsets.push_back(0);
  } else {
    const size_t step = CMD_SAMPLES / 4;
    for (size_t off = 0; off + CMD_SAMPLES <= pcm.size(); off += step)
      offsets.push_back(off);
    offsets.push_back(pcm.size() - CMD_SAMPLES);
  }
  float best_score = 0.0f;
  int best_id = 0;
  for (size_t off : offsets) {
    std::vector<float> window(
        pcm.begin() + off,
        pcm.begin() + std::min(off + CMD_SAMPLES, pcm.size()));
    auto img = pcmToImage(window, CMD_SAMPLES);
    std::vector<std::shared_ptr<BaseImage>> inputs = {img};
    std::vector<std::shared_ptr<ModelOutputInfo>> outputs;
    cmd_model->inference(inputs, outputs);
    if (outputs.empty()) continue;
    auto cls = std::static_pointer_cast<ModelClassificationInfo>(outputs[0]);
    if (cls->topk_class_ids.empty()) continue;
    int id = cls->topk_class_ids[0];
    float score = cls->topk_scores.empty() ? 0.0f : cls->topk_scores[0];
    // 模型阈值已设为 0，未过阈值时返回的仍是 background 概率，换算成指令类概率
    float cmd_score = (id == 1) ? score : (1.0f - score);
    if (cmd_score > best_score) {
      best_score = cmd_score;
      best_id = (id == 1) ? 1 : 0;
    }
  }
  // CLS_SOUND_COMMAND_NIHAOSHIYUN: 0=background, 1=nihaoshiyun
  last_cmd_id = best_id;
  if (best_id == 1 && best_score >= threshold)
    return {"nihaoshiyun", best_score};
  return {"", best_score};
}

std::vector<float> Pipeline::featureToFloat(
    const std::shared_ptr<ModelOutputInfo> &info) {
  auto feat = std::static_pointer_cast<ModelFeatureInfo>(info);
  int dim = feat->embedding_num;
  std::vector<float> emb(dim);
  if (feat->embedding_type == TDLDataType::FP32) {
    memcpy(emb.data(), feat->embedding, dim * sizeof(float));
  } else if (feat->embedding_type == TDLDataType::INT8) {
    int8_t *src = reinterpret_cast<int8_t *>(feat->embedding);
    for (int i = 0; i < dim; i++) emb[i] = static_cast<float>(src[i]);
  } else if (feat->embedding_type == TDLDataType::UINT8) {
    uint8_t *src = reinterpret_cast<uint8_t *>(feat->embedding);
    for (int i = 0; i < dim; i++) emb[i] = static_cast<float>(src[i]);
  }
  return emb;
}

std::vector<float> Pipeline::extractEmbedding(const std::vector<float> &pcm) {
  // 声纹模型上限 3s，长则截断（model 内部也会截断）
  auto img = pcmToImage(pcm, 3 * SAMPLE_RATE);
  std::vector<std::shared_ptr<BaseImage>> inputs = {img};
  std::vector<std::shared_ptr<ModelOutputInfo>> outputs;
  speaker_model->inference(inputs, outputs);
  if (outputs.empty()) return {};
  return featureToFloat(outputs[0]);
}

// 交互提示期间继续喂 VAD（丢弃音频），避免停顿导致 VAD 状态陈旧
static void pumpVadOnly(Pipeline &pl, PingPong &pp, int wait_ms) {
  std::unique_lock<std::mutex> lock(pp.mtx);
  if (wait_ms > 0) {
    pp.cv.wait_for(lock, std::chrono::milliseconds(wait_ms),
                   [&] { return pp.ready[0] || pp.ready[1]; });
  }
  int i = pp.ready[0] ? 0 : (pp.ready[1] ? 1 : -1);
  if (i < 0) return;
  pp.ready[i] = 0;
  pp.is_final[i] = 0;
  lock.unlock();
  auto bin_data = ImageFactory::createImage(FRAME_BYTES, 1, ImageFormat::GRAY,
                                            TDLDataType::UINT8, true);
  memcpy(bin_data->getVirtualAddress()[0], pp.buf[i], FRAME_BYTES);
  std::shared_ptr<ModelOutputInfo> vad_out;
  std::map<std::string, float> vad_params = {{"is_final", 0.0f}};
  pl.vad_model->inference(bin_data, vad_out, vad_params);
}

// 等待用户输入一行（期间不阻塞麦克风采集线程）；返回 false 表示程序退出
static bool promptLine(const std::string &prompt, std::string &out,
                       Pipeline &pl, PingPong &pp, std::atomic<bool> &gRun) {
  printf("%s", prompt.c_str());
  fflush(stdout);
  out.clear();
  while (gRun.load()) {
    fd_set rfds;
    FD_ZERO(&rfds);
    FD_SET(STDIN_FILENO, &rfds);
    struct timeval tv = {0, 50000};
    int r = select(STDIN_FILENO + 1, &rfds, nullptr, nullptr, &tv);
    if (r > 0) {
      if (!std::getline(std::cin, out)) return false;
      size_t b = out.find_first_not_of(" \t\r\n");
      if (b == std::string::npos) {
        out.clear();
      } else {
        size_t e = out.find_last_not_of(" \t\r\n");
        out = out.substr(b, e - b + 1);
      }
      return true;
    }
    pumpVadOnly(pl, pp, 0);
  }
  return false;
}

// ============================================================
// infer 线程
// ============================================================
static void inferThread(PingPong &pp, std::atomic<bool> &gRun, Pipeline &pl,
                        SpeakerLibrary &lib, const std::string &lib_path,
                        bool enroll_enable, int samples_per_speaker,
                        int *enroll_seq) {
  std::vector<float> speech;
  bool in_speech = false;

  // 录制状态
  bool enrolling = false;
  std::string enroll_name;
  int enroll_next_seq = *enroll_seq;

  long frame_idx = 0;
  long speech_start_frame = 0;
  printf("Pipeline ready: waiting for speech (say the command to enroll)\n");
  fflush(stdout);
  while (gRun.load()) {
    std::unique_lock<std::mutex> lock(pp.mtx);
    pp.cv.wait(lock,
               [&] { return pp.ready[0] || pp.ready[1] || !gRun.load(); });
    if (!gRun.load()) break;
    int i = pp.ready[0] ? 0 : 1;
    int final_flag = pp.is_final[i];
    pp.ready[i] = 0;
    pp.is_final[i] = 0;
    lock.unlock();

    auto bin_data = ImageFactory::createImage(FRAME_BYTES, 1, ImageFormat::GRAY,
                                              TDLDataType::UINT8, true);
    memcpy(bin_data->getVirtualAddress()[0], pp.buf[i], FRAME_BYTES);
    int16_t *pcm_i16 = reinterpret_cast<int16_t *>(pp.buf[i]);
    std::vector<float> frame(FRAME_SAMPLES);
    for (int j = 0; j < FRAME_SAMPLES; j++) frame[j] = pcm_i16[j] / 32768.0f;

    // VAD
    std::shared_ptr<ModelOutputInfo> vad_out;
    std::map<std::string, float> vad_params = {{"is_final", (float)final_flag}};
    pl.vad_model->inference(bin_data, vad_out, vad_params);
    auto vad_meta = std::static_pointer_cast<ModelVADInfo>(vad_out);
    bool start_event = vad_meta && vad_meta->start_event;
    bool end_event = vad_meta && vad_meta->end_event;

    // 每秒一帧；每 10 帧打印一次状态，便于判断 capture/VAD 是否在工作
    if (++frame_idx % 10 == 0) {
      double energy = 0.0;
      for (float v : frame) energy += v * v;
      energy = std::sqrt(energy / frame.size());
      printf("[status] 已采集 %ld 秒, 音量rms=%.4f\n", frame_idx, energy);
      fflush(stdout);
    }

    if (start_event && !in_speech) {
      in_speech = true;
      speech.clear();
      speech_start_frame = frame_idx;
    }
    if (in_speech) {
      speech.insert(speech.end(), frame.begin(), frame.end());
    }
    bool seg_end = in_speech && (end_event || final_flag);
    if (!seg_end) continue;

    in_speech = false;
    float duration = speech.size() / static_cast<float>(SAMPLE_RATE);

    printf("[vad] frame %ld -> %ld, 语音 %.1fs\n", speech_start_frame,
           frame_idx, duration);
    fflush(stdout);

    if (enrolling) {
      // 录制阶段：一段语音必须同时满足 1) 识别到指令词 2) 声纹计算成功，
      // 才计为一条样本并进入下一条录制
      auto cmd = pl.recognizeCommand(speech, CMD_ENROLL_THRESHOLD);
      if (cmd.first.empty()) {
        printf(
            "[enroll] no command in segment (%.1fs, cmd_prob=%.2f), ignored "
            "(%d/%d)\n",
            duration, cmd.second, lib.pendingSamples(enroll_name),
            samples_per_speaker);
        continue;
      }
      auto emb = pl.extractEmbedding(speech);
      if (emb.empty()) {
        printf("[enroll] embedding failed, ignored (%d/%d)\n",
               lib.pendingSamples(enroll_name), samples_per_speaker);
        continue;
      }
      auto st = lib.addSample(enroll_name, emb.data(), (int)emb.size());
      if (st == SpeakerLibrary::Status::kOk) {
        printf("[enroll] %s: %d/%d samples (cmd=%.2f, %.1fs)\n",
               enroll_name.c_str(), lib.pendingSamples(enroll_name),
               samples_per_speaker, cmd.second, duration);
      }
      if (lib.pendingSamples(enroll_name) >= samples_per_speaker) {
        printf("\n[enroll] %d/%d samples done\n", samples_per_speaker,
               samples_per_speaker);
        // 交互式命名：录满 samples_per_speaker 条后输入姓名（回车使用默认名）
        std::string name;
        while (gRun.load()) {
          std::string prompt =
              "[enroll] 请输入姓名（回车使用默认名 " + enroll_name + "）: ";
          if (!promptLine(prompt, name, pl, pp, gRun)) {
            name.clear();
            break;
          }
          if (name.empty()) name = enroll_name;
          auto rst = lib.rename(enroll_name, name);
          if (rst == SpeakerLibrary::Status::kOk) {
            enroll_name = name;
            break;
          }
          if (rst == SpeakerLibrary::Status::kExists) {
            printf("[enroll] 姓名 '%s' 已存在，请换一个\n", name.c_str());
            continue;
          }
          printf("[enroll] 姓名无效\n");
        }
        if (!gRun.load() && name.empty()) {
          lib.cancelEnroll(enroll_name);
          enrolling = false;
          break;
        }
        bool saved = false;
        auto fst = lib.finishEnroll(enroll_name, &saved);
        if (fst == SpeakerLibrary::Status::kOk) {
          printf("[enroll] %s done, %zu speakers\n", enroll_name.c_str(),
                 lib.names().size());
          if (!lib_path.empty()) {
            auto sst = lib.save(lib_path);
            printf("[enroll] save %s: %s\n", lib_path.c_str(),
                   sst == SpeakerLibrary::Status::kOk ? "ok" : "failed");
          }
        } else {
          printf("[enroll] finish failed (%d)\n", (int)fst);
          lib.cancelEnroll(enroll_name);
        }
        enrolling = false;
        if (lib.size() >= lib.config().max_speakers) {
          printf("[enroll] 声纹库已满（%d 人），保存并退出\n", lib.size());
          gRun.store(false);
          break;
        }
        std::string ans;
        if (!promptLine("[enroll] 继续录入下一位? [y/N]: ", ans, pl, pp, gRun))
          ans = "";
        if (ans == "y" || ans == "Y" || ans == "yes") {
          printf("[enroll] 请下一位说指令开始录入\n");
        } else {
          printf("[enroll] 已保存到 %s，退出\n",
                 lib_path.empty() ? "(none)" : lib_path.c_str());
          gRun.store(false);
          break;
        }
      }
      continue;
    }

    // 识别阶段：先判断指令，只有命中指令才跑声纹模型（节省算力）
    auto cmd = pl.recognizeCommand(speech, CMD_THRESHOLD);
    if (cmd.first.empty()) {
      printf(
          "[segment %.1fs] command=none(cmd_prob=%.2f, id=%d), skip speaker\n",
          duration, cmd.second, pl.last_cmd_id);
      continue;
    }
    auto emb = pl.extractEmbedding(speech);
    auto spk = lib.identify(emb);
    printf(
        "[segment %.1fs] command=%s(cmd_prob=%.2f, id=%d) speaker=%s(%.2f)\n",
        duration, cmd.first.c_str(), cmd.second, pl.last_cmd_id,
        spk.first.c_str(), spk.second);

    if (enroll_enable && cmd.first.empty()) {
      continue;
    }
    if (enroll_enable) {
      // 语音指令触发录制：只有库中不存在的新说话人才进入录制，已录入的人
      // 只做识别；触发句本身也是一条有效样本，直接计为第 1 条
      if (spk.first != "unknown") {
        printf("[enroll] 已识别为 %s(%.2f)，不重复录入\n", spk.first.c_str(),
               spk.second);
        continue;
      }
      if (lib.size() >= lib.config().max_speakers) {
        printf("[enroll] library full (%d speakers), cannot enroll\n",
               lib.size());
        continue;
      }
      if (emb.empty()) {
        printf("[enroll] embedding failed, cannot enroll\n");
        continue;
      }
      enroll_name = "speaker_" + std::to_string(enroll_next_seq);
      auto st = lib.beginEnroll(enroll_name);
      if (st == SpeakerLibrary::Status::kOk) {
        enroll_next_seq++;
        enrolling = true;
        printf("[enroll] 新说话人，开始录入 %s，请再说 %d 句指令词\n",
               enroll_name.c_str(), samples_per_speaker - 1);
        auto ast = lib.addSample(enroll_name, emb.data(), (int)emb.size());
        if (ast == SpeakerLibrary::Status::kOk) {
          printf("[enroll] %s: %d/%d samples (cmd=%.2f, %.1fs)\n",
                 enroll_name.c_str(), lib.pendingSamples(enroll_name),
                 samples_per_speaker, cmd.second, duration);
        }
      } else {
        printf("[enroll] begin failed (%d)\n", (int)st);
      }
    }
  }
  *enroll_seq = enroll_next_seq;
}

// ============================================================
// WAV Capture / Mic Capture 线程（与现有 sample 一致）
// ============================================================
static void wavCaptureThread(const std::string &wav_path, PingPong &pp,
                             std::atomic<bool> &gRun) {
  std::vector<float> pcm;
  if (!readWavPcm(wav_path, pcm)) {
    printf("Failed to read WAV: %s\n", wav_path.c_str());
    gRun.store(false);
    pp.cv.notify_one();
    return;
  }
  printf("WAV loaded: %s, %.1fs\n", wav_path.c_str(),
         pcm.size() / static_cast<float>(SAMPLE_RATE));
  int total = (int)pcm.size(), offset = 0;
  while (offset < total && gRun.load()) {
    int n = std::min(FRAME_SAMPLES, total - offset);
    std::vector<int16_t> chunk(FRAME_SAMPLES, 0);
    for (int i = 0; i < n; i++) {
      float v = std::max(-1.0f, std::min(1.0f, pcm[offset + i]));
      chunk[i] = static_cast<int16_t>(v * 32767.0f);
    }
    std::unique_lock<std::mutex> lock(pp.mtx);
    int idx = pp.write_idx;
    memcpy(pp.buf[idx], chunk.data(), FRAME_BYTES);
    pp.ready[idx] = 1;
    pp.is_final[idx] = (offset + n >= total) ? 1 : 0;
    pp.write_idx = 1 - idx;
    pp.cv.notify_one();
    lock.unlock();
    offset += n;
    usleep(200000);
  }
  gRun.store(false);
  pp.cv.notify_one();
}

static void micCaptureThread(PingPong &pp, std::atomic<bool> &gRun) {
  const int PERIOD_SAMPLES = 640, PERIOD_BYTES = PERIOD_SAMPLES * 2, LOOP = 25;
  AUDIO_FRAME_S stFrame;
  AEC_FRAME_S stAecFrm;
  uint8_t buffer[FRAME_BYTES];
  while (gRun.load()) {
    for (int i = 0; i < LOOP; ++i) {
      if (CVI_AI_GetFrame(0, 0, &stFrame, &stAecFrm, -1) != 0) continue;
      memcpy(buffer + i * PERIOD_BYTES, (uint8_t *)stFrame.u64VirAddr[0],
             PERIOD_BYTES);
    }
    std::unique_lock<std::mutex> lock(pp.mtx);
    int idx = pp.write_idx;
    memcpy(pp.buf[idx], buffer, FRAME_BYTES);
    pp.ready[idx] = 1;
    pp.is_final[idx] = 0;
    pp.write_idx = 1 - idx;
    pp.cv.notify_one();
    lock.unlock();
  }
}

static void setupAudio() {
  AIO_ATTR_S attr;
  attr.enSamplerate = (AUDIO_SAMPLE_RATE_E)16000;
  attr.u32ChnCnt = 1;
  attr.enSoundmode = AUDIO_SOUND_MODE_MONO;
  attr.enBitwidth = AUDIO_BIT_WIDTH_16;
  attr.enWorkmode = AIO_MODE_I2S_MASTER;
  attr.u32EXFlag = 0;
  attr.u32FrmNum = 10;
  attr.u32PtNumPerFrm = 640;
  attr.u32ClkSel = 0;
  attr.enI2sType = AIO_I2STYPE_INNERCODEC;
  CVI_AI_SetPubAttr(0, &attr);
  CVI_AI_Enable(0);
  CVI_AI_EnableChn(0, 0);
  CVI_AI_SetVolume(0, 30);
  printf("Microphone initialized.\n");
}

static void usage(const char *prog) {
  printf("Usage: %s -v <vad> -s <speaker> -c <command> [-l lib.bin] [-T thr]\n",
         prog);
  printf("          [-e] [-n samples] [-i wav] [-r wav]\n");
  printf("  -v  VAD FSMN model path\n");
  printf("  -s  FEATURE_SPEAKER model path\n");
  printf("  -c  CLS_SOUND_COMMAND_NIHAOSHIYUN model path\n");
  printf("  -l  speaker library file (default speaker_lib.bin)\n");
  printf("  -T  speaker similarity threshold (default 0.468)\n");
  printf("  -e  enable interactive enrollment (3 samples per speaker, then\n");
  printf("      input name and choose continue or save & exit)\n");
  printf("  -n  samples per speaker for enrollment (default 3)\n");
  printf("  -i  pre-enroll from wav files: \"name:wav1,wav2;...\"\n");
  printf("  -r  replay a wav file instead of microphone\n");
}

int main(int argc, char **argv) {
  std::string vad_path, speaker_path, cmd_path;
  std::string lib_path = "speaker_lib.bin";
  std::string pre_enroll, replay_wav;
  float threshold = 0.468f;
  int samples_per_speaker = 3;
  bool enroll_enable = false;

  int opt;
  while ((opt = getopt(argc, argv, "v:s:c:l:T:i:r:n:eh")) != -1) {
    switch (opt) {
      case 'v':
        vad_path = optarg;
        break;
      case 's':
        speaker_path = optarg;
        break;
      case 'c':
        cmd_path = optarg;
        break;
      case 'l':
        lib_path = optarg;
        break;
      case 'T':
        threshold = atof(optarg);
        break;
      case 'i':
        pre_enroll = optarg;
        break;
      case 'r':
        replay_wav = optarg;
        break;
      case 'n':
        samples_per_speaker = atoi(optarg);
        break;
      case 'e':
        enroll_enable = true;
        break;
      case 'h':
        usage(argv[0]);
        return 0;
      default:
        usage(argv[0]);
        return -1;
    }
  }
  if (vad_path.empty() || speaker_path.empty() || cmd_path.empty()) {
    usage(argv[0]);
    return -1;
  }
  if (samples_per_speaker <= 0) samples_per_speaker = 3;

  TDLModelFactory &factory = TDLModelFactory::getInstance();
  factory.loadModelConfig();

  Pipeline pl;
  pl.vad_model = factory.getModel("VAD_FSMN", vad_path);
  pl.speaker_model = factory.getModel("FEATURE_SPEAKER", speaker_path);
  pl.cmd_model = factory.getModel("CLS_SOUND_COMMAND_NIHAOSHIYUN", cmd_path);
  if (pl.cmd_model) pl.cmd_model->setModelThreshold(0.0f);  // 阈值由本程序判断
  if (!pl.vad_model || !pl.speaker_model || !pl.cmd_model) {
    printf("model load failed (vad=%d speaker=%d cmd=%d)\n",
           (int)(bool)pl.vad_model, (int)(bool)pl.speaker_model,
           (int)(bool)pl.cmd_model);
    return -1;
  }

  SpeakerLibrary::Config cfg;
  cfg.max_speakers = 5;
  cfg.samples_per_speaker = samples_per_speaker;
  cfg.threshold = threshold;
  SpeakerLibrary lib(cfg);

  // 先从文件恢复声纹库（除 EOF 外错误不阻塞）
  auto lst = lib.load(lib_path);
  if (lst == SpeakerLibrary::Status::kOk) {
    printf("Loaded speaker library %s: %d speakers\n", lib_path.c_str(),
           lib.size());
    for (auto &n : lib.names())
      printf("  - %s (%d samples)\n", n.c_str(), lib.sampleCount(n));
  } else if (lst == SpeakerLibrary::Status::kNotFound) {
    printf("No speaker library at %s, starting empty\n", lib_path.c_str());
  } else {
    printf("Load speaker library %s failed (%d), starting empty\n",
           lib_path.c_str(), (int)lst);
  }

  // 可选：启动前用 wav 预注册
  if (!pre_enroll.empty()) {
    std::string r = pre_enroll;
    while (!r.empty()) {
      size_t colon = r.find(':');
      if (colon == std::string::npos) break;
      std::string name = r.substr(0, colon);
      r = r.substr(colon + 1);
      size_t semi = r.find(';');
      std::string list = (semi == std::string::npos) ? r : r.substr(0, semi);
      r = (semi == std::string::npos) ? "" : r.substr(semi + 1);
      if (lib.size() >= lib.config().max_speakers) {
        printf("library full, skip %s\n", name.c_str());
        break;
      }
      if (lib.beginEnroll(name) != SpeakerLibrary::Status::kOk) {
        printf("beginEnroll %s failed\n", name.c_str());
        continue;
      }
      std::string wav_list = list;
      while (!wav_list.empty()) {
        size_t comma = wav_list.find(',');
        std::string wav =
            (comma == std::string::npos) ? wav_list : wav_list.substr(0, comma);
        wav_list =
            (comma == std::string::npos) ? "" : wav_list.substr(comma + 1);
        std::vector<float> pcm;
        if (!readWavPcm(wav, pcm)) {
          printf("read wav failed: %s\n", wav.c_str());
          continue;
        }
        auto emb = pl.extractEmbedding(pcm);
        if (emb.empty()) continue;
        if (lib.addSample(name, emb.data(), (int)emb.size()) ==
                SpeakerLibrary::Status::kOk &&
            lib.pendingSamples(name) >= samples_per_speaker) {
          lib.finishEnroll(name);
          printf("Pre-enrolled %s (%d samples)\n", name.c_str(),
                 lib.sampleCount(name));
          break;
        }
      }
      if (lib.hasPending(name)) {
        lib.cancelEnroll(name);
        printf("Pre-enroll %s incomplete, cancelled\n", name.c_str());
      }
    }
    if (!lib_path.empty()) lib.save(lib_path);
  }

  PingPong pp;
  std::atomic<bool> gRun(true);
  int enroll_seq = 0;
  std::thread capture_t;
  if (!replay_wav.empty()) {
    capture_t =
        std::thread(wavCaptureThread, replay_wav, std::ref(pp), std::ref(gRun));
  } else {
    setupAudio();
    capture_t = std::thread(micCaptureThread, std::ref(pp), std::ref(gRun));
  }
  std::thread infer_t(inferThread, std::ref(pp), std::ref(gRun), std::ref(pl),
                      std::ref(lib), std::cref(lib_path), enroll_enable,
                      samples_per_speaker, &enroll_seq);
  capture_t.join();
  infer_t.join();
  printf("Done. speakers=%d\n", lib.size());
  return 0;
}
