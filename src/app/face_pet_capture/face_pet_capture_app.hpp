#ifndef FACE_PET_CAPTURE_APP_HPP
#define FACE_PET_CAPTURE_APP_HPP

#include "app/app_task.hpp"
#include "components/snapshot/object_snapshot.hpp"
#include "components/video_decoder/video_decoder_type.hpp"
#include "encoder/image_encoder/image_encoder.hpp"
#include "nn/tdl_model_factory.hpp"
#include "utils/common_utils.hpp"

class FacePetCaptureApp : public AppTask {
 public:
  FacePetCaptureApp(const std::string &task_name,
                    const std::string &json_config,
                    bool skip_input_alloc = false);
  ~FacePetCaptureApp() {}

  int32_t addPipeline(const std::string &pipeline_name,
                      int32_t frame_buffer_size,
                      const nlohmann::json &pipeline_cfg);
  int32_t getResult(const std::string &pipeline_name, Packet &result) override;
  std::shared_ptr<ImageEncoder> getImageEncoder(
      const std::string &pipeline_name);
  std::shared_ptr<ObjectSnapshot> getSnapshot(const std::string &pipeline_name);
  int32_t init() override;
  int32_t release() override;

 private:
  std::shared_ptr<PipelineNode> getVideoNode(const nlohmann::json &node_config);
  std::shared_ptr<PipelineNode> getObjectDetectionNode(
      const nlohmann::json &node_config);

  std::shared_ptr<PipelineNode> getTrackNode(const nlohmann::json &node_config);
  std::shared_ptr<PipelineNode> getLandmarkDetectionNode(
      const nlohmann::json &node_config);
  std::shared_ptr<PipelineNode> getSnapshotNode(
      const nlohmann::json &node_config);
  std::shared_ptr<PipelineNode> getFeatureExtractionNode(
      const nlohmann::json &node_config);
  std::shared_ptr<PipelineNode> getClipImageFeatureNode(
      const nlohmann::json &node_config);
  std::shared_ptr<PipelineNode> getFaceAttributeNode(
      const nlohmann::json &node_config);
  std::shared_ptr<PipelineNode> getResizeImageNode(
      const nlohmann::json &node_config);
  std::string model_dir_;

  std::map<std::string, std::shared_ptr<BaseModel>> model_map_;

  NodeFactory node_factory_;
};

#endif
