#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "audio/speaker_library.hpp"

namespace {

std::vector<float> makeEmb(int dim, int seed) {
  std::vector<float> v(dim);
  for (int i = 0; i < dim; i++) {
    v[i] = std::sin(static_cast<float>(seed) * 0.37f + i * 0.11f);
  }
  return v;
}

}  // namespace

class SpeakerLibraryTest : public ::testing::Test {
 protected:
  void SetUp() override { lib_ = SpeakerLibrary(); }
  SpeakerLibrary lib_;
};

TEST_F(SpeakerLibraryTest, EnrollAndIdentify) {
  const int dim = 16;
  ASSERT_EQ(lib_.beginEnroll("alice"), SpeakerLibrary::Status::kOk);
  for (int i = 0; i < 5; i++) {
    auto e = makeEmb(dim, 100);
    ASSERT_EQ(lib_.addSample("alice", e.data(), dim),
              SpeakerLibrary::Status::kOk);
  }
  EXPECT_TRUE(lib_.hasPending("alice"));
  ASSERT_EQ(lib_.finishEnroll("alice"), SpeakerLibrary::Status::kOk);
  EXPECT_EQ(lib_.size(), 1);
  EXPECT_EQ(lib_.sampleCount("alice"), 5);

  auto query = makeEmb(dim, 100);
  auto res = lib_.identify(query);
  EXPECT_EQ(res.first, "alice");
  EXPECT_GT(res.second, 0.9f);

  std::vector<float> other(dim, 0.0f);
  other[0] = 1.0f;
  auto res2 = lib_.identify(other);
  EXPECT_EQ(res2.first, "unknown");
}

TEST_F(SpeakerLibraryTest, MaxSamplesEnforced) {
  const int dim = 8;
  auto e = makeEmb(dim, 1);
  ASSERT_EQ(lib_.beginEnroll("a"), SpeakerLibrary::Status::kOk);
  for (int i = 0; i < 5; i++) {
    ASSERT_EQ(lib_.addSample("a", e.data(), dim), SpeakerLibrary::Status::kOk);
  }
  EXPECT_EQ(lib_.addSample("a", e.data(), dim),
            SpeakerLibrary::Status::kInvalidArg);
  EXPECT_EQ(lib_.pendingSamples("a"), 5);
  EXPECT_EQ(lib_.finishEnroll("a"), SpeakerLibrary::Status::kOk);
}

TEST_F(SpeakerLibraryTest, NotEnoughSamples) {
  const int dim = 8;
  auto e = makeEmb(dim, 1);
  ASSERT_EQ(lib_.beginEnroll("a"), SpeakerLibrary::Status::kOk);
  ASSERT_EQ(lib_.addSample("a", e.data(), dim), SpeakerLibrary::Status::kOk);
  EXPECT_EQ(lib_.finishEnroll("a"), SpeakerLibrary::Status::kNotEnoughSamples);
  lib_.cancelEnroll("a");
  EXPECT_EQ(lib_.size(), 0);
}

TEST_F(SpeakerLibraryTest, MaxSpeakersFive) {
  const int dim = 8;
  for (int s = 0; s < 5; s++) {
    std::string name = "p" + std::to_string(s);
    ASSERT_EQ(lib_.beginEnroll(name), SpeakerLibrary::Status::kOk);
    auto e = makeEmb(dim, s + 1);
    for (int i = 0; i < 5; i++) {
      ASSERT_EQ(lib_.addSample(name, e.data(), dim),
                SpeakerLibrary::Status::kOk);
    }
    ASSERT_EQ(lib_.finishEnroll(name), SpeakerLibrary::Status::kOk);
  }
  EXPECT_EQ(lib_.size(), 5);
  EXPECT_EQ(lib_.beginEnroll("p6"), SpeakerLibrary::Status::kFull);
}

TEST_F(SpeakerLibraryTest, DuplicateNameRejected) {
  const int dim = 8;
  auto e = makeEmb(dim, 1);
  ASSERT_EQ(lib_.beginEnroll("a"), SpeakerLibrary::Status::kOk);
  for (int i = 0; i < 5; i++) lib_.addSample("a", e.data(), dim);
  ASSERT_EQ(lib_.finishEnroll("a"), SpeakerLibrary::Status::kOk);
  EXPECT_EQ(lib_.beginEnroll("a"), SpeakerLibrary::Status::kExists);
}

TEST_F(SpeakerLibraryTest, RenamePendingAndFinalized) {
  const int dim = 8;
  auto e = makeEmb(dim, 1);
  ASSERT_EQ(lib_.beginEnroll("tmp"), SpeakerLibrary::Status::kOk);
  ASSERT_EQ(lib_.rename("tmp", "alice"), SpeakerLibrary::Status::kOk);
  for (int i = 0; i < 5; i++) {
    ASSERT_EQ(lib_.addSample("alice", e.data(), dim),
              SpeakerLibrary::Status::kOk);
  }
  ASSERT_EQ(lib_.finishEnroll("alice"), SpeakerLibrary::Status::kOk);
  EXPECT_EQ(lib_.rename("alice", "bob"), SpeakerLibrary::Status::kOk);
  EXPECT_EQ(lib_.identify(e).first, "bob");
  EXPECT_EQ(lib_.rename("alice", "c"), SpeakerLibrary::Status::kNotFound);
  EXPECT_EQ(lib_.rename("bob", ""), SpeakerLibrary::Status::kInvalidArg);
  EXPECT_EQ(lib_.rename("bob", "bob"), SpeakerLibrary::Status::kOk);
  ASSERT_EQ(lib_.beginEnroll("x"), SpeakerLibrary::Status::kOk);
  EXPECT_EQ(lib_.rename("x", "bob"), SpeakerLibrary::Status::kExists);
}

TEST_F(SpeakerLibraryTest, InvalidArgs) {
  const int dim = 8;
  auto e = makeEmb(dim, 1);
  EXPECT_EQ(lib_.beginEnroll(""), SpeakerLibrary::Status::kInvalidArg);
  EXPECT_EQ(lib_.addSample("nope", e.data(), dim),
            SpeakerLibrary::Status::kNotFound);
  EXPECT_EQ(lib_.beginEnroll("a"), SpeakerLibrary::Status::kOk);
  EXPECT_EQ(lib_.addSample("a", nullptr, dim),
            SpeakerLibrary::Status::kInvalidArg);
  EXPECT_EQ(lib_.addSample("a", e.data(), 0),
            SpeakerLibrary::Status::kInvalidArg);
  EXPECT_EQ(lib_.addSample("a", e.data(), dim), SpeakerLibrary::Status::kOk);
  EXPECT_EQ(lib_.addSample("a", e.data(), dim + 1),
            SpeakerLibrary::Status::kInvalidArg);
}

TEST_F(SpeakerLibraryTest, SaveLoadRoundTrip) {
  const int dim = 12;
  std::string path = "/tmp/speaker_library_test.bin";
  std::remove(path.c_str());
  ASSERT_EQ(lib_.beginEnroll("alice"), SpeakerLibrary::Status::kOk);
  auto ea = makeEmb(dim, 7);
  for (int i = 0; i < 5; i++) lib_.addSample("alice", ea.data(), dim);
  ASSERT_EQ(lib_.finishEnroll("alice"), SpeakerLibrary::Status::kOk);

  ASSERT_EQ(lib_.save(path), SpeakerLibrary::Status::kOk);

  SpeakerLibrary loaded;
  ASSERT_EQ(loaded.load(path), SpeakerLibrary::Status::kOk);
  EXPECT_EQ(loaded.size(), 1);
  EXPECT_EQ(loaded.sampleCount("alice"), 5);
  auto res = loaded.identify(ea);
  EXPECT_EQ(res.first, "alice");

  loaded.remove("alice");
  EXPECT_EQ(loaded.size(), 0);
  std::remove(path.c_str());
}

TEST_F(SpeakerLibraryTest, LoadAcceptsMoreSamplesThanConfig) {
  const int dim = 8;
  std::string path = "/tmp/speaker_library_more_samples.bin";
  std::remove(path.c_str());
  auto e = makeEmb(dim, 7);
  ASSERT_EQ(lib_.beginEnroll("alice"), SpeakerLibrary::Status::kOk);
  for (int i = 0; i < 5; i++)
    ASSERT_EQ(lib_.addSample("alice", e.data(), dim),
              SpeakerLibrary::Status::kOk);
  ASSERT_EQ(lib_.finishEnroll("alice"), SpeakerLibrary::Status::kOk);
  ASSERT_EQ(lib_.save(path), SpeakerLibrary::Status::kOk);

  SpeakerLibrary::Config cfg;
  cfg.samples_per_speaker = 3;
  SpeakerLibrary lib3(cfg);
  ASSERT_EQ(lib3.load(path), SpeakerLibrary::Status::kOk);
  EXPECT_EQ(lib3.size(), 1);
  EXPECT_EQ(lib3.identify(e).first, "alice");
}

TEST_F(SpeakerLibraryTest, LoadMissingOrCorrupt) {
  std::string path = "/tmp/speaker_library_none.bin";
  std::remove(path.c_str());
  EXPECT_EQ(lib_.load(path), SpeakerLibrary::Status::kNotFound);

  std::string bad = "/tmp/speaker_library_bad.bin";
  FILE *fp = fopen(bad.c_str(), "wb");
  fputs("garbage", fp);
  fclose(fp);
  EXPECT_EQ(lib_.load(bad), SpeakerLibrary::Status::kInvalidArg);
  std::remove(bad.c_str());
}

TEST_F(SpeakerLibraryTest, ThresholdControlsUnknown) {
  const int dim = 8;
  auto e = makeEmb(dim, 1);
  ASSERT_EQ(lib_.beginEnroll("a"), SpeakerLibrary::Status::kOk);
  for (int i = 0; i < 5; i++) lib_.addSample("a", e.data(), dim);
  ASSERT_EQ(lib_.finishEnroll("a"), SpeakerLibrary::Status::kOk);
  lib_.setThreshold(0.999f);
  auto res = lib_.identify(makeEmb(dim, 2));
  EXPECT_EQ(res.first, "unknown");
}
