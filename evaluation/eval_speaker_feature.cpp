#include <sys/stat.h>
#include <algorithm>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "audio_classification/speaker_recognition.hpp"
#include "model/base_model.hpp"
#include "tdl_model_factory.hpp"
#include "utils/tdl_log.hpp"

// WAV 文件头部结构（PCM 格式，44 字节）
struct WavHeader {
  char riff[4];              // "RIFF"
  uint32_t file_size;        // 文件大小 - 8
  char wave[4];              // "WAVE"
  char fmt[4];               // "fmt "
  uint32_t fmt_size;         // fmt chunk 大小（16 for PCM）
  uint16_t audio_format;     // 1 = PCM
  uint16_t channels;         // 声道数
  uint32_t sample_rate;      // 采样率
  uint32_t byte_rate;        // 字节率
  uint16_t block_align;      // 块对齐
  uint16_t bits_per_sample;  // 位深
  char data[4];              // "data"
  uint32_t data_size;        // data chunk 大小
};

static_assert(sizeof(WavHeader) == 44, "WavHeader must be 44 bytes");

// 进度条
static void showProgressBar(int current, int total, int bar_width = 50) {
  float progress = float(current) / total;
  int pos = bar_width * progress;

  std::cout << "[";
  for (int i = 0; i < bar_width; ++i) {
    if (i < pos)
      std::cout << "=";
    else if (i == pos)
      std::cout << ">";
    else
      std::cout << " ";
  }
  std::cout << "] " << int(progress * 100.0) << "% (" << current << "/" << total
            << ")\r";
  std::cout.flush();

  if (current == total) {
    std::cout << std::endl;
  }
}

// 读取 WAV 文件，跳过头部返回 PCM 数据
static bool readWavPcm(const std::string &path, std::vector<uint8_t> &pcm,
                       int &sample_rate) {
  std::ifstream f(path, std::ios::binary);
  if (!f.is_open()) {
    printf("Failed to open: %s\n", path.c_str());
    return false;
  }

  WavHeader header;
  f.read(reinterpret_cast<char *>(&header), sizeof(WavHeader));
  if (!f || std::string(header.riff, 4) != "RIFF" ||
      std::string(header.wave, 4) != "WAVE") {
    printf("Invalid WAV header: %s\n", path.c_str());
    return false;
  }

  sample_rate = header.sample_rate;

  // 跳过 fmt chunk 剩余部分（如果 fmt_size > 16），重新查找 "data" chunk
  if (header.fmt_size > 16) {
    f.seekg(sizeof(WavHeader) + header.fmt_size - 16, std::ios::beg);
    char chunk_id[4];
    uint32_t chunk_size;
    while (f.read(chunk_id, 4)) {
      f.read(reinterpret_cast<char *>(&chunk_size), 4);
      if (std::string(chunk_id, 4) == "data") {
        header.data_size = chunk_size;
        break;
      }
      f.seekg(chunk_size, std::ios::cur);
    }
  }

  pcm.resize(header.data_size);
  f.read(reinterpret_cast<char *>(pcm.data()), header.data_size);
  if (!f) {
    printf("Failed to read PCM data: %s\n", path.c_str());
    return false;
  }

  return true;
}

// 获取不带后缀的文件名
static std::string basenameNoExt(const std::string &path) {
  size_t pos = path.find_last_of("/\\");
  std::string filename =
      (pos == std::string::npos) ? path : path.substr(pos + 1);
  size_t dot = filename.find_last_of('.');
  return (dot == std::string::npos) ? filename : filename.substr(0, dot);
}

int main(int argc, char **argv) {
  if (argc != 6) {
    printf(
        "Usage: %s <model_id> <model_path> <file_list> <dataset_dir> "
        "<output>\n",
        argv[0]);
    printf("  model_id   : e.g. FEATURE_SPEAKER\n");
    printf("  model_path : full path to bmodel file\n");
    printf("  file_list  : text file with WAV filenames (one per line)\n");
    printf("  dataset_dir: directory containing the WAV files\n");
    printf("  output     : output text file\n");
    printf(
        "  e.g. %s FEATURE_SPEAKER /models/cv184x/xxx.bmodel "
        "file_list.txt /data/speak3d/ output.txt\n",
        argv[0]);
    return -1;
  }

  std::string model_id = argv[1];
  std::string model_path = argv[2];
  std::string file_list_path = argv[3];
  std::string dataset_dir = argv[4];
  std::string output_file = argv[5];

  // 读取文件列表
  std::vector<std::string> wav_files;
  {
    std::ifstream ifs(file_list_path);
    std::string line;
    while (std::getline(ifs, line)) {
      // trim
      line.erase(0, line.find_first_not_of(" \t\r\n"));
      line.erase(line.find_last_not_of(" \t\r\n") + 1);
      if (!line.empty()) wav_files.push_back(line);
    }
  }

  if (wav_files.empty()) {
    printf("No files found in: %s\n", file_list_path.c_str());
    return -1;
  }
  printf("Found %zu files in %s\n", wav_files.size(), file_list_path.c_str());

  // 加载模型
  TDLModelFactory &model_factory = TDLModelFactory::getInstance();
  model_factory.loadModelConfig();

  std::shared_ptr<BaseModel> model =
      model_factory.getModel(model_id, model_path);
  if (!model) {
    printf("Failed to create model: %s\n", model_id.c_str());
    return -1;
  }
  printf("Model loaded: %s\n", model_id.c_str());

  // 打开输出文件
  std::ofstream ofs(output_file);
  if (!ofs) {
    printf("Failed to open output: %s\n", output_file.c_str());
    return -1;
  }

  // 逐个处理
  int success = 0;
  int failed = 0;

  for (size_t i = 0; i < wav_files.size(); ++i) {
    if ((i + 1) % 100 == 0 || i + 1 == wav_files.size()) {
      showProgressBar(i + 1, wav_files.size());
    }

    const std::string &wav_name = wav_files[i];
    std::string wav_path = dataset_dir + "/" + wav_name;

    std::vector<uint8_t> pcm;
    int sample_rate = 0;
    if (!readWavPcm(wav_path, pcm, sample_rate)) {
      printf("  Skip: %s\n", wav_path.c_str());
      failed++;
      continue;
    }

    int frame_size = pcm.size();
    auto bin_data = ImageFactory::createImage(frame_size, 1, ImageFormat::GRAY,
                                              TDLDataType::UINT8, true);
    memcpy(bin_data->getVirtualAddress()[0], pcm.data(), frame_size);

    std::vector<std::shared_ptr<BaseImage>> input_images = {bin_data};
    std::vector<std::shared_ptr<ModelOutputInfo>> outputs;
    if (model->inference(input_images, outputs) != 0 || outputs.empty()) {
      printf("  Inference failed: %s\n", wav_path.c_str());
      failed++;
      continue;
    }

    auto output = outputs[0];
    if (output->getType() != ModelOutputType::FEATURE_EMBEDDING) {
      failed++;
      continue;
    }

    auto feature = std::static_pointer_cast<ModelFeatureInfo>(output);
    int dim = feature->embedding_num;

    // 写入文本格式: wav_name#val1 val2 ...
    ofs << wav_name << "#";
    if (feature->embedding_type == TDLDataType::FP32) {
      float *emb = reinterpret_cast<float *>(feature->embedding);
      for (int j = 0; j < dim; ++j)
        ofs << emb[j] << (j == dim - 1 ? "\n" : " ");
    } else if (feature->embedding_type == TDLDataType::INT8) {
      int8_t *emb = reinterpret_cast<int8_t *>(feature->embedding);
      for (int j = 0; j < dim; ++j)
        ofs << static_cast<float>(emb[j]) << (j == dim - 1 ? "\n" : " ");
    } else {
      failed++;
      continue;
    }
    success++;
  }

  printf("\nDone. Success: %d, Failed: %d, Output: %s\n", success, failed,
         output_file.c_str());

  // 汇总音频长度适配统计
  auto speaker_model = std::dynamic_pointer_cast<SpeakerRecognition>(model);
  if (speaker_model) {
    printf("Audio length stats: padded=%d, truncated=%d\n",
           speaker_model->getPaddedCount(), speaker_model->getTruncatedCount());
  }
  return 0;
}
