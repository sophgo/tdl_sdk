#pragma once
#include <string>
#include <utility>
#include <vector>

// Persistent speaker (voiceprint) library.
//
// Each speaker owns a list of normalized embedding samples collected during
// enrollment. Recognition compares the L2-normalized query embedding against
// each speaker's centroid (normalized mean of its samples) using cosine
// similarity.
class SpeakerLibrary {
 public:
  struct Config {
    int max_speakers = 5;         // maximum number of enrolled speakers
    int samples_per_speaker = 5;  // samples required to finish enrollment
    float threshold = 0.468f;     // cosine similarity threshold
  };

  enum class Status {
    kOk = 0,
    kExists,      // speaker already enrolled
    kFull,        // reached max_speakers
    kNotFound,    // speaker not exist
    kInvalidArg,  // empty name / wrong dim / null data
    kNotEnoughSamples,
  };

  SpeakerLibrary();
  explicit SpeakerLibrary(const Config &config);
  ~SpeakerLibrary() = default;

  const Config &config() const { return config_; }
  void setThreshold(float threshold) { config_.threshold = threshold; }

  // Enrollment.
  Status beginEnroll(const std::string &name);
  Status addSample(const std::string &name, const float *embedding, int dim);
  Status finishEnroll(const std::string &name, bool *saved = nullptr);
  void cancelEnroll(const std::string &name);
  int pendingSamples(const std::string &name) const;

  // Observation (same as beginEnroll + addSample, used during enrollment).
  bool hasPending(const std::string &name) const;

  // Recognition. Returns ("unknown", best_score) if below threshold or empty.
  std::pair<std::string, float> identify(const float *embedding, int dim) const;
  std::pair<std::string, float> identify(
      const std::vector<float> &embedding) const {
    return identify(embedding.data(), static_cast<int>(embedding.size()));
  }

  // Management.
  Status rename(const std::string &old_name, const std::string &new_name);
  Status remove(const std::string &name);
  void clear();
  int size() const { return static_cast<int>(speakers_.size()); }
  std::vector<std::string> names() const;
  int sampleCount(const std::string &name) const;
  int embeddingDim() const { return dim_; }

  // Persistence (simple binary format, little-endian, versioned).
  Status save(const std::string &path) const;
  Status load(const std::string &path);

 private:
  struct Speaker {
    std::string name;
    std::vector<std::vector<float>> samples;  // normalized
    std::vector<float> centroid;              // normalized mean
    bool finalized = false;
  };

  Speaker *find(const std::string &name);
  const Speaker *find(const std::string &name) const;
  static float cosine(const float *a, const float *b, int dim);
  static void normalize(float *v, int dim);

  Config config_;
  int dim_ = 0;
  std::vector<Speaker> speakers_;
};
