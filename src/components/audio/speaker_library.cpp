#include "audio/speaker_library.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <unordered_set>

namespace {
constexpr char kMagic[8] = {'T', 'D', 'L', 'S', 'P', 'K', 'V', '1'};
constexpr uint32_t kVersion = 1;
constexpr uint32_t kMaxSamplesInFile = 64;
}  // namespace

SpeakerLibrary::SpeakerLibrary() : SpeakerLibrary(Config()) {}

SpeakerLibrary::SpeakerLibrary(const Config &config) : config_(config) {}

SpeakerLibrary::Speaker *SpeakerLibrary::find(const std::string &name) {
  for (auto &s : speakers_) {
    if (s.name == name) return &s;
  }
  return nullptr;
}

const SpeakerLibrary::Speaker *SpeakerLibrary::find(
    const std::string &name) const {
  for (const auto &s : speakers_) {
    if (s.name == name) return &s;
  }
  return nullptr;
}

void SpeakerLibrary::normalize(float *v, int dim) {
  double norm = 0.0;
  for (int i = 0; i < dim; i++) norm += static_cast<double>(v[i]) * v[i];
  norm = std::sqrt(norm);
  if (norm > 1e-12) {
    for (int i = 0; i < dim; i++) v[i] = static_cast<float>(v[i] / norm);
  } else {
    for (int i = 0; i < dim; i++) v[i] = 0.0f;
  }
}

float SpeakerLibrary::cosine(const float *a, const float *b, int dim) {
  double dot = 0.0;
  double na = 0.0;
  double nb = 0.0;
  for (int i = 0; i < dim; i++) {
    dot += static_cast<double>(a[i]) * b[i];
    na += static_cast<double>(a[i]) * a[i];
    nb += static_cast<double>(b[i]) * b[i];
  }
  if (na <= 1e-24 || nb <= 1e-24) return 0.0f;
  return static_cast<float>(dot / (std::sqrt(na) * std::sqrt(nb)));
}

SpeakerLibrary::Status SpeakerLibrary::beginEnroll(const std::string &name) {
  if (name.empty()) return Status::kInvalidArg;
  if (find(name)) return Status::kExists;
  for (auto &s : speakers_) {
    if (!s.finalized && s.name == name) return Status::kExists;
  }
  if (size() >= config_.max_speakers) return Status::kFull;
  // 未完成的临时条目也占用名额；其在 finish 前不会参与识别。
  for (const auto &s : speakers_) {
    if (!s.finalized) return Status::kExists;  // 一次只允许一个进行中会话
  }
  Speaker sp;
  sp.name = name;
  speakers_.push_back(std::move(sp));
  return Status::kOk;
}

bool SpeakerLibrary::hasPending(const std::string &name) const {
  const Speaker *s = find(name);
  return s != nullptr && !s->finalized;
}

int SpeakerLibrary::pendingSamples(const std::string &name) const {
  const Speaker *s = find(name);
  if (!s || s->finalized) return 0;
  return static_cast<int>(s->samples.size());
}

SpeakerLibrary::Status SpeakerLibrary::addSample(const std::string &name,
                                                 const float *embedding,
                                                 int dim) {
  if (name.empty() || embedding == nullptr || dim <= 0) {
    return Status::kInvalidArg;
  }
  if (dim_ == 0) dim_ = dim;
  if (dim != dim_) return Status::kInvalidArg;
  Speaker *s = find(name);
  if (!s) return Status::kNotFound;
  if (s->finalized) return Status::kExists;
  if (static_cast<int>(s->samples.size()) >= config_.samples_per_speaker) {
    return Status::kInvalidArg;
  }
  std::vector<float> v(embedding, embedding + dim);
  normalize(v.data(), dim);
  s->samples.push_back(std::move(v));
  return Status::kOk;
}

SpeakerLibrary::Status SpeakerLibrary::finishEnroll(const std::string &name,
                                                    bool *saved) {
  if (saved) *saved = false;
  Speaker *s = find(name);
  if (!s) return Status::kNotFound;
  if (s->finalized) return Status::kExists;
  if (static_cast<int>(s->samples.size()) < config_.samples_per_speaker) {
    return Status::kNotEnoughSamples;
  }
  // 质心 = 各样本归一化向量的均值，再归一化
  std::vector<float> centroid(dim_, 0.0f);
  for (const auto &v : s->samples) {
    for (int i = 0; i < dim_; i++) centroid[i] += v[i];
  }
  normalize(centroid.data(), dim_);
  s->centroid = std::move(centroid);
  s->finalized = true;
  if (saved) *saved = true;
  return Status::kOk;
}

void SpeakerLibrary::cancelEnroll(const std::string &name) {
  Speaker *s = find(name);
  if (s && !s->finalized)
    speakers_.erase(speakers_.begin() + (s - speakers_.data()));
}

std::pair<std::string, float> SpeakerLibrary::identify(const float *embedding,
                                                       int dim) const {
  if (embedding == nullptr || dim <= 0 || dim != dim_) {
    return {"unknown", -1.0f};
  }
  const std::string unknown = "unknown";
  float best = -1.0f;
  const Speaker *best_sp = nullptr;
  for (const auto &s : speakers_) {
    if (!s.finalized || s.centroid.empty()) continue;
    float score = cosine(embedding, s.centroid.data(), dim);
    if (score > best) {
      best = score;
      best_sp = &s;
    }
  }
  if (!best_sp || best < config_.threshold) return {unknown, best};
  return {best_sp->name, best};
}

SpeakerLibrary::Status SpeakerLibrary::rename(const std::string &old_name,
                                              const std::string &new_name) {
  if (new_name.empty()) return Status::kInvalidArg;
  Speaker *s = find(old_name);
  if (!s) return Status::kNotFound;
  if (old_name == new_name) return Status::kOk;
  if (find(new_name)) return Status::kExists;
  s->name = new_name;
  return Status::kOk;
}

SpeakerLibrary::Status SpeakerLibrary::remove(const std::string &name) {
  Speaker *s = find(name);
  if (!s) return Status::kNotFound;
  speakers_.erase(speakers_.begin() + (s - speakers_.data()));
  return Status::kOk;
}

void SpeakerLibrary::clear() {
  speakers_.clear();
  dim_ = 0;
}

std::vector<std::string> SpeakerLibrary::names() const {
  std::vector<std::string> out;
  for (const auto &s : speakers_) {
    if (s.finalized) out.push_back(s.name);
  }
  return out;
}

int SpeakerLibrary::sampleCount(const std::string &name) const {
  const Speaker *s = find(name);
  if (!s || !s->finalized) return 0;
  return static_cast<int>(s->samples.size());
}

SpeakerLibrary::Status SpeakerLibrary::save(const std::string &path) const {
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  if (!f.is_open()) return Status::kInvalidArg;
  f.write(kMagic, sizeof(kMagic));
  uint32_t version = kVersion;
  int32_t dim = dim_;
  int32_t nspeakers = 0;
  for (const auto &s : speakers_) {
    if (s.finalized) nspeakers++;
  }
  f.write(reinterpret_cast<const char *>(&version), sizeof(version));
  f.write(reinterpret_cast<const char *>(&dim), sizeof(dim));
  f.write(reinterpret_cast<const char *>(&nspeakers), sizeof(nspeakers));
  for (const auto &s : speakers_) {
    if (!s.finalized) continue;
    uint32_t name_len = static_cast<uint32_t>(s.name.size());
    f.write(reinterpret_cast<const char *>(&name_len), sizeof(name_len));
    f.write(s.name.data(), name_len);
    uint32_t nsamples = static_cast<uint32_t>(s.samples.size());
    f.write(reinterpret_cast<const char *>(&nsamples), sizeof(nsamples));
    for (const auto &v : s.samples) {
      f.write(reinterpret_cast<const char *>(v.data()),
              static_cast<std::streamsize>(v.size() * sizeof(float)));
    }
  }
  f.flush();
  return f.good() ? Status::kOk : Status::kInvalidArg;
}

SpeakerLibrary::Status SpeakerLibrary::load(const std::string &path) {
  std::ifstream f(path, std::ios::binary);
  if (!f.is_open()) return Status::kNotFound;
  char magic[sizeof(kMagic)];
  f.read(magic, sizeof(magic));
  if (!f.good() || std::memcmp(magic, kMagic, sizeof(kMagic)) != 0) {
    return Status::kInvalidArg;
  }
  uint32_t version = 0;
  int32_t dim = 0;
  int32_t nspeakers = 0;
  f.read(reinterpret_cast<char *>(&version), sizeof(version));
  f.read(reinterpret_cast<char *>(&dim), sizeof(dim));
  f.read(reinterpret_cast<char *>(&nspeakers), sizeof(nspeakers));
  if (!f.good() || version != kVersion || dim <= 0 || dim > 4096 ||
      nspeakers < 0 || nspeakers > config_.max_speakers) {
    return Status::kInvalidArg;
  }
  std::vector<Speaker> loaded;
  std::unordered_set<std::string> seen;
  for (int32_t i = 0; i < nspeakers; i++) {
    uint32_t name_len = 0;
    f.read(reinterpret_cast<char *>(&name_len), sizeof(name_len));
    if (!f.good() || name_len == 0 || name_len > 1024) {
      return Status::kInvalidArg;
    }
    Speaker sp;
    sp.name.resize(name_len);
    f.read(&sp.name[0], name_len);
    uint32_t nsamples = 0;
    f.read(reinterpret_cast<char *>(&nsamples), sizeof(nsamples));
    // 库文件可能由 samples_per_speaker 不同的配置写入（如 5 条 -> 3 条），
    // 这里只做存储上限校验，不要求与当前配置的录入条数一致
    if (!f.good() || nsamples == 0 || nsamples > kMaxSamplesInFile) {
      return Status::kInvalidArg;
    }
    for (uint32_t j = 0; j < nsamples; j++) {
      std::vector<float> v(dim);
      f.read(reinterpret_cast<char *>(v.data()),
             static_cast<std::streamsize>(dim * sizeof(float)));
      if (!f.good()) return Status::kInvalidArg;
      normalize(v.data(), dim);
      sp.samples.push_back(std::move(v));
    }
    if (!seen.insert(sp.name).second) return Status::kInvalidArg;
    sp.centroid.assign(dim, 0.0f);
    for (const auto &v : sp.samples) {
      for (int k = 0; k < dim; k++) sp.centroid[k] += v[k];
    }
    normalize(sp.centroid.data(), dim);
    sp.finalized = true;
    loaded.push_back(std::move(sp));
  }
  speakers_ = std::move(loaded);
  dim_ = dim;
  return Status::kOk;
}
