#include "face_pet_capture_app.hpp"
#include <inttypes.h>
#include <algorithm>
#include <cstdio>
#include <deque>
#include <json.hpp>
#include "app/app_data_types.hpp"
#include "components/snapshot/object_quality.hpp"
#include "components/tracker/tracker_types.hpp"
#include "components/video_decoder/video_decoder_type.hpp"
#include "utils/tdl_log.hpp"

namespace {
// VPSS 预处理器允许的最小裁剪尺寸（与 vpss_preprocessor.cpp 中保持一致）
constexpr int kMinFaceCropSize = 32;

// 逐帧表情模式的跨帧状态：track_id -> 已发布类别 / 最近结果窗口 / 最后出现帧
struct FaceEmotionState {
  std::map<uint64_t, int> published;
  std::map<uint64_t, std::deque<int>> history;
  std::map<uint64_t, uint64_t> last_seen;
};
}  // namespace

typedef enum {
  OBJECT_FACE = 0,
  OBJECT_HEAD = 1,
  OBJECT_PERSON = 2,
  OBJECT_PET = 3,
} FaceCapObjectClass;

template <typename T>
T getNodeData(const std::string &node_name, PtrFrameInfo &frame_info) {
  if (frame_info->node_data_.find(node_name) == frame_info->node_data_.end()) {
    printf("node %s not found\n", node_name.c_str());
    assert(false);
  }
  return frame_info->node_data_[node_name].get<T>();
}

FacePetCaptureApp::FacePetCaptureApp(const std::string &task_name,
                                     const std::string &json_config,
                                     bool skip_input_alloc)
    : AppTask(task_name, json_config, skip_input_alloc) {}

int32_t FacePetCaptureApp::init() {
  std::string model_dir = json_config_.at("model_dir").get<std::string>();
  int32_t frame_buffer_size =
      json_config_.at("frame_buffer_size").get<int32_t>();
  if (json_config_.contains("model_config")) {
    TDLModelFactory::getInstance().loadModelConfig(
        json_config_.at("model_config"));
  } else {
    TDLModelFactory::getInstance().loadModelConfig();
  }
  TDLModelFactory::getInstance().setModelDir(model_dir);
  for (const auto &pl : json_config_.at("pipelines")) {
    // a) 名称
    std::string pipeline_name = pl.at("name").get<std::string>();
    std::cout << "pipeline: " << pipeline_name << "\n";
    addPipeline(pipeline_name, frame_buffer_size, pl);
  }
  return 0;
}

int32_t FacePetCaptureApp::addPipeline(const std::string &pipeline_name,
                                       int32_t frame_buffer_size,
                                       const nlohmann::json &pipeline_cfg) {
  std::shared_ptr<PipelineChannel> face_capture_channel =
      std::make_shared<PipelineChannel>(pipeline_name, frame_buffer_size);
  const nlohmann::json &nodes_cfg = pipeline_cfg.at("nodes");
  // snapshot / feature 节点可按需关闭：纯出流场景不需要抓拍和特征提取
  bool enable_snapshot = pipeline_cfg.value("enable_snapshot", true);
  bool enable_feature = pipeline_cfg.value("enable_feature", true);
  auto get_config = [](const std::string &key, const nlohmann::json &node_cfg) {
    if (node_cfg.contains(key)) {
      return node_cfg.at(key);
    }
    return nlohmann::json();
  };

#ifdef VIDEO_ENABLE
  if (nodes_cfg.contains("video_node")) {
    face_capture_channel->addNode(
        getVideoNode(get_config("video_node", nodes_cfg)));
    face_capture_channel->setExternalFrame(false);
  }
#endif

  face_capture_channel->addNode(
      getObjectDetectionNode(get_config("object_detection_node", nodes_cfg)));
  face_capture_channel->addNode(
      getTrackNode(get_config("track_node", nodes_cfg)));
  face_capture_channel->addNode(getLandmarkDetectionNode(
      get_config("landmark_detection_node", nodes_cfg)));
  if (enable_snapshot) {
    face_capture_channel->addNode(
        getSnapshotNode(get_config("snapshot_node", nodes_cfg)));
  }
  if (enable_feature) {
    face_capture_channel->addNode(getFeatureExtractionNode(
        get_config("feature_extraction_node", nodes_cfg)));
  }
  if (nodes_cfg.contains("clip_image_feature_node")) {
    face_capture_channel->addNode(getClipImageFeatureNode(
        get_config("clip_image_feature_node", nodes_cfg)));
  }
  face_capture_channel->addNode(
      getFaceAttributeNode(get_config("face_attribute_node", nodes_cfg)));

  // 添加图像缩放节点
  if (nodes_cfg.contains("resize_image_node")) {
    face_capture_channel->addNode(
        getResizeImageNode(get_config("resize_image_node", nodes_cfg)));
  }

  face_capture_channel->start();
  pipeline_channels_[pipeline_name] = face_capture_channel;

  auto lambda_clear_func = [](PtrFrameInfo &frame_info) {
    frame_info->frame_id_ = 0;
    // TO
    auto iter = frame_info->node_data_.begin();
    while (iter != frame_info->node_data_.end()) {
      if (iter->first != "image") {
        iter = frame_info->node_data_.erase(iter);
      } else {
        iter++;
      }
    }
  };
  face_capture_channel->setClearFrameFunc(lambda_clear_func);
  LOGI("add pipeline %s\n", pipeline_name.c_str());
  return 0;
}

int32_t FacePetCaptureApp::getResult(const std::string &pipeline_name,
                                     Packet &result) {
  std::shared_ptr<FacePetCaptureResult> face_pet_capture_result =
      std::make_shared<FacePetCaptureResult>();
  PtrFrameInfo frame_info =
      pipeline_channels_[pipeline_name]->getProcessedFrame(0);
  if (frame_info == nullptr) {
    LOGW("frame_info is nullptr for pipeline %s\n", pipeline_name.c_str());
    result = Packet::make(face_pet_capture_result);
    return 0;
  }

  if (frame_info->node_data_.find("image") == frame_info->node_data_.end()) {
    LOGE("image node not found in frame_info for pipeline %s\n",
         pipeline_name.c_str());
    result = Packet::make(face_pet_capture_result);
    return -1;
  }
  auto image =
      frame_info->node_data_["image"].get<std::shared_ptr<BaseImage>>();

  face_pet_capture_result->image = image;
  face_pet_capture_result->frame_id = frame_info->frame_id_;
  face_pet_capture_result->frame_width = frame_info->frame_width;
  face_pet_capture_result->frame_height = frame_info->frame_height;

  if (frame_info->node_data_.find("source_width") !=
      frame_info->node_data_.end()) {
    face_pet_capture_result->source_width =
        frame_info->node_data_["source_width"].get<uint32_t>();
    face_pet_capture_result->source_height =
        frame_info->node_data_["source_height"].get<uint32_t>();
  } else {
    face_pet_capture_result->source_width = frame_info->frame_width;
    face_pet_capture_result->source_height = frame_info->frame_height;
  }

  face_pet_capture_result->face_snapshots =
      frame_info->node_data_.find("snapshots") != frame_info->node_data_.end()
          ? getNodeData<std::vector<ObjectSnapshotInfo>>("snapshots",
                                                         frame_info)
          : std::vector<ObjectSnapshotInfo>();
  face_pet_capture_result->features =
      frame_info->node_data_.find("features") != frame_info->node_data_.end()
          ? getNodeData<std::map<uint64_t, std::vector<float>>>("features",
                                                                frame_info)
          : std::map<uint64_t, std::vector<float>>();
  face_pet_capture_result->face_attributes =
      frame_info->node_data_.find("face_attributes") !=
              frame_info->node_data_.end()
          ? getNodeData<
                std::map<uint64_t, std::map<TDLObjectAttributeType, float>>>(
                "face_attributes", frame_info)
          : std::map<uint64_t, std::map<TDLObjectAttributeType, float>>();
  face_pet_capture_result->face_emotion =
      frame_info->node_data_.find("face_emotion") !=
              frame_info->node_data_.end()
          ? getNodeData<std::map<uint64_t, int>>("face_emotion", frame_info)
          : std::map<uint64_t, int>();
  if (image == nullptr) {
    result = Packet::make(face_pet_capture_result);
    return -1;  // return here, for final force all snapshots
  }
  face_pet_capture_result->face_boxes =
      getNodeData<std::vector<ObjectBoxLandmarkInfo>>("face_meta", frame_info);
  face_pet_capture_result->person_boxes =
      getNodeData<std::vector<ObjectBoxInfo>>("person_meta", frame_info);
  face_pet_capture_result->pet_boxes =
      getNodeData<std::vector<ObjectBoxInfo>>("pet_meta", frame_info);
  face_pet_capture_result->track_results =
      getNodeData<std::vector<TrackerInfo>>("track_results", frame_info);

  if (getChannelNodeName(pipeline_name, 0) == "video_node") {
    pipeline_channels_[pipeline_name]->addFreeFrame(std::move(frame_info));
  }
  result = Packet::make(face_pet_capture_result);
  return 0;
}

std::shared_ptr<ImageEncoder> FacePetCaptureApp::getImageEncoder(
    const std::string &pipeline_name) {
  std::shared_ptr<PipelineNode> snapshot_node =
      pipeline_channels_[pipeline_name]->getNode("snapshot_node");
  if (snapshot_node == nullptr) {
    return nullptr;
  }
  return snapshot_node->getWorker()
      ->get<std::shared_ptr<ObjectSnapshot>>()
      ->getImageEncoder();
}

std::shared_ptr<ObjectSnapshot> FacePetCaptureApp::getSnapshot(
    const std::string &pipeline_name) {
  if (pipeline_channels_.find(pipeline_name) == pipeline_channels_.end()) {
    return nullptr;
  }
  std::shared_ptr<PipelineNode> snapshot_node =
      pipeline_channels_[pipeline_name]->getNode("snapshot_node");
  if (snapshot_node == nullptr) {
    return nullptr;
  }
  return snapshot_node->getWorker()->get<std::shared_ptr<ObjectSnapshot>>();
}

int32_t FacePetCaptureApp::release() {
  for (auto &channel : pipeline_channels_) {
    channel.second->stop();
  }
  pipeline_channels_.clear();
  return 0;
}

#ifdef VIDEO_ENABLE
std::shared_ptr<PipelineNode> FacePetCaptureApp::getVideoNode(
    const nlohmann::json &node_config) {
  std::string video_type = node_config.at("video_type");
  std::string video_path = node_config.at("video_path");
  VideoDecoderType decoder_type = VideoDecoderType::UNKNOWN;
  if (video_type == "image_folder") {
    decoder_type = VideoDecoderType::IMAGE_FOLDER;
  } else if (video_type == "vi") {
    decoder_type = VideoDecoderType::VI;
  } else if (video_type == "opencv") {
    decoder_type = VideoDecoderType::OPENCV;
  } else {
    LOGE("Unsupported video type: %s\n", video_type.c_str());
    assert(false);
  }
  std::shared_ptr<VideoDecoder> video_decoder =
      VideoDecoderFactory::createVideoDecoder(decoder_type);

  std::map<std::string, int> video_decoder_config = {
      {"is_loop", static_cast<int>(node_config.at("is_loop"))}};
  int32_t ret = video_decoder->init(video_path, video_decoder_config);
  if (ret != 0) {
    LOGE("video_decoder init failed\n");
    assert(false);
  }
  std::shared_ptr<PipelineNode> video_node =
      std::make_shared<PipelineNode>(Packet::make(video_decoder));
  video_node->setName("video_node");

  auto lambda_func = [](PtrFrameInfo &frame_info, Packet &packet) -> int32_t {
    std::shared_ptr<VideoDecoder> video_decoder =
        packet.get<std::shared_ptr<VideoDecoder>>();
    std::shared_ptr<BaseImage> image = nullptr;

    int ret = video_decoder->read(image);

    if (ret != 0) {
      std::cout << "video_decoder read failed" << std::endl;
      // assert(false);
    }
    frame_info->node_data_["image"] = Packet::make(image);
    frame_info->frame_id_ = video_decoder->getFrameId();
    if (frame_info->frame_id_ == 0) {
      frame_info->frame_width = image->getWidth();
      frame_info->frame_height = image->getHeight();
    }
    return 0;
  };
  video_node->setProcessFunc(lambda_func);
  video_node->setFristNode(true);

  return video_node;
}
#endif

std::shared_ptr<PipelineNode> FacePetCaptureApp::getObjectDetectionNode(
    const nlohmann::json &node_config) {
  std::shared_ptr<BaseModel> object_detection_model = nullptr;
  if (model_map_.count("object_detection")) {
    object_detection_model = model_map_["object_detection"];
  } else {
    object_detection_model = TDLModelFactory::getInstance().getModel(
        ModelType::YOLOV8N_DET_FACE_HEAD_PERSON_PET);
    model_map_["object_detection"] = object_detection_model;
  }
  std::shared_ptr<PipelineNode> object_detection_node =
      node_factory_.createModelNode(object_detection_model);
  object_detection_node->setName("object_detection_node");

  auto lambda_func = [](PtrFrameInfo &frame_info, Packet &packet) -> int32_t {
    std::shared_ptr<BaseModel> object_detection_model =
        packet.get<std::shared_ptr<BaseModel>>();
    auto image =
        frame_info->node_data_["image"].get<std::shared_ptr<BaseImage>>();
    if (image == nullptr) {
      std::cout << "image is nullptr" << std::endl;
      return -1;
    }

    std::shared_ptr<ModelOutputInfo> out_data = nullptr;
    int32_t ret = object_detection_model->inference(image, out_data);
    if (ret != 0) {
      std::cout << "object_detection_model process failed" << std::endl;
      assert(false);
    }

    std::shared_ptr<ModelBoxInfo> object_meta =
        std::dynamic_pointer_cast<ModelBoxInfo>(out_data);

    frame_info->node_data_["object_meta"] = Packet::make(object_meta->bboxes);

    LOGI("frame id:%" PRIu64 ", detecte object size: %d\n",
         frame_info->frame_id_, object_meta->bboxes.size());

    return 0;
  };
  object_detection_node->setProcessFunc(lambda_func);

  if (node_config.contains("config_thresh")) {
    double thresh = node_config.at("config_thresh");
    object_detection_model->setModelThreshold(thresh);
  }

  return object_detection_node;
}

std::shared_ptr<PipelineNode> FacePetCaptureApp::getTrackNode(
    const nlohmann::json &node_config) {
  std::shared_ptr<Tracker> tracker =
      TrackerFactory::createTracker(TrackerType::TDL_MOT_SORT);
  std::shared_ptr<PipelineNode> track_node =
      std::make_shared<PipelineNode>(Packet::make(tracker));
  track_node->setName("track_node");
  std::map<TDLObjectType, TDLObjectType> object_pair_config;
  object_pair_config[OBJECT_TYPE_FACE] = OBJECT_TYPE_PERSON;
  tracker->setPairConfig(object_pair_config);

  auto lambda_func = [](PtrFrameInfo &frame_info, Packet &packet) -> int32_t {
    auto image =
        frame_info->node_data_["image"].get<std::shared_ptr<BaseImage>>();
    if (image == nullptr) {
      std::cout << "image is nullptr" << std::endl;
      return -1;
    }
    std::shared_ptr<Tracker> tracker = packet.get<std::shared_ptr<Tracker>>();
    tracker->setImgSize(image->getWidth(), image->getHeight());
    std::vector<ObjectBoxInfo> object_infos =
        frame_info->node_data_["object_meta"].get<std::vector<ObjectBoxInfo>>();

    std::vector<ObjectBoxInfo> bbox_infos;
    std::vector<ObjectBoxLandmarkInfo> face_landmark_bbox;
    std::vector<ObjectBoxInfo> face_bbox;
    std::vector<ObjectBoxInfo> head_bbox;

    std::vector<ObjectBoxInfo> person_bbox;
    std::vector<ObjectBoxInfo> pet_bbox;

    for (auto &object_info : object_infos) {
      if (object_info.class_id == FaceCapObjectClass::OBJECT_FACE) {
        object_info.object_type = TDLObjectType::OBJECT_TYPE_FACE;
        bbox_infos.push_back(object_info);

        ObjectBoxLandmarkInfo box;
        box.class_id = 0;
        box.object_type = TDLObjectType::OBJECT_TYPE_FACE;
        box.score = object_info.score;
        box.x1 = object_info.x1;
        box.y1 = object_info.y1;
        box.x2 = object_info.x2;
        box.y2 = object_info.y2;
        face_landmark_bbox.push_back(box);

        face_bbox.push_back(object_info);

      } else if (object_info.class_id == FaceCapObjectClass::OBJECT_PERSON) {
        object_info.object_type = TDLObjectType::OBJECT_TYPE_PERSON;
        bbox_infos.push_back(object_info);
        person_bbox.push_back(object_info);

      } else if (object_info.class_id == FaceCapObjectClass::OBJECT_HEAD) {
        head_bbox.push_back(object_info);
      } else if (object_info.class_id == FaceCapObjectClass::OBJECT_PET) {
        pet_bbox.push_back(object_info);
      } else {
        continue;
      }
    }

    std::vector<float> face_head_quality;
    ObjectQualityHelper::getFaceQuality(face_bbox, head_bbox,
                                        face_head_quality);

    frame_info->node_data_["face_head_quality"] =
        Packet::make(face_head_quality);
    frame_info->node_data_["face_meta"] =
        Packet::make(face_landmark_bbox);  // face_meta without landmarks
    frame_info->node_data_["person_meta"] = Packet::make(person_bbox);
    frame_info->node_data_["pet_meta"] = Packet::make(pet_bbox);

    std::vector<TrackerInfo> track_results;
    tracker->track(bbox_infos, frame_info->frame_id_, track_results);
    frame_info->node_data_["track_results"] = Packet::make(track_results);

    LOGI("frame id:%" PRIu64 ", track size: %d\n", frame_info->frame_id_,
         track_results.size());

    return 0;
  };
  track_node->setProcessFunc(lambda_func);

  return track_node;
}

std::shared_ptr<PipelineNode> FacePetCaptureApp::getLandmarkDetectionNode(
    const nlohmann::json &node_config) {
  std::shared_ptr<BaseModel> landmark_detection_model = nullptr;
  if (model_map_.count("landmark_detection")) {
    landmark_detection_model = model_map_["landmark_detection"];
  } else {
    landmark_detection_model =
        TDLModelFactory::getInstance().getModel(ModelType::KEYPOINT_FACE_V2);
    model_map_["landmark_detection"] = landmark_detection_model;
  }
  std::shared_ptr<PipelineNode> landmark_detection_node =
      node_factory_.createModelNode(landmark_detection_model);
  landmark_detection_node->setName("landmark_detection_node");

  auto lambda_func = [](PtrFrameInfo &frame_info, Packet &packet) -> int32_t {
    std::shared_ptr<BaseModel> landmark_detection_model =
        packet.get<std::shared_ptr<BaseModel>>();
    auto image =
        frame_info->node_data_["image"].get<std::shared_ptr<BaseImage>>();
    if (image == nullptr) {
      std::cout << "image is nullptr" << std::endl;
      return -1;
    }

    std::vector<TrackerInfo> track_results =
        frame_info->node_data_["track_results"].get<std::vector<TrackerInfo>>();

    std::vector<ObjectBoxLandmarkInfo> face_infos =
        frame_info->node_data_["face_meta"]
            .get<std::vector<ObjectBoxLandmarkInfo>>();

    std::vector<ObjectBoxLandmarkInfo> rescale_face_infos =
        frame_info->node_data_["face_meta"]
            .get<std::vector<ObjectBoxLandmarkInfo>>();

    const std::vector<float> &face_head_quality =
        frame_info->node_data_["face_head_quality"].get<std::vector<float>>();

    if (face_head_quality.size() != face_infos.size()) {
      std::cout << "face_head_quality.size() != face_infos.size()" << std::endl;
      assert(false);
    }

    // float quality_threshold = 0.5;

    int img_width = (int)image->getWidth();
    int img_height = (int)image->getHeight();

    std::map<uint64_t, std::shared_ptr<BaseImage>> crop_face_imgs = {};

    for (auto &t : track_results) {
      if (t.box_info_.object_type == TDLObjectType::OBJECT_TYPE_FACE) {
        if (t.obj_idx_ != -1 && face_head_quality[t.obj_idx_] > 0.4) {
          ObjectBoxLandmarkInfo face_info = rescale_face_infos[t.obj_idx_];
          // 1. 计算原始框的宽高和中心
          float orig_w = face_info.x2 - face_info.x1;
          float orig_h = face_info.y2 - face_info.y1;
          float cx = face_info.x1 + orig_w * 0.5f;
          float cy = face_info.y1 + orig_h * 0.5f;

          // 2. 决定裁剪区域的方形区域
          int crop_w = int(std::max(orig_w, orig_h) + 0.5f);
          int crop_h = crop_w;

          // VPSS 预处理要求裁剪区域不小于 32x32，过小的脸直接跳过，
          // 避免 cropResize 返回 nullptr 后传入推理导致崩溃
          if (crop_w < kMinFaceCropSize || crop_w > img_width ||
              crop_w > img_height) {
            continue;
          }

          // 3. 如果有最小裁剪限度，也可以在这里保证不小于它
          float scale = crop_w < 128 ? 128.0f / crop_w : 256.0f / crop_w;

          int dst_width = int(crop_w * scale + 0.5f);
          int dst_height = int(crop_h * scale + 0.5f);

          // 4. 以中心为基准，计算左上角
          int crop_x = int(cx - crop_w * 0.5f + 0.5f);
          int crop_y = int(cy - crop_h * 0.5f + 0.5f);

          // 5. 边界控制：保证整个裁剪框在图像内部
          if (crop_x < 0) crop_x = 0;
          if (crop_y < 0) crop_y = 0;
          if (crop_x + crop_w > img_width)
            crop_x = std::max(0, img_width - crop_w);
          if (crop_y + crop_h > img_height)
            crop_y = std::max(0, img_height - crop_h);

          rescale_face_infos[t.obj_idx_].x1 =
              (rescale_face_infos[t.obj_idx_].x1 - crop_x) * scale;
          rescale_face_infos[t.obj_idx_].y1 =
              (rescale_face_infos[t.obj_idx_].y1 - crop_y) * scale;
          rescale_face_infos[t.obj_idx_].x2 =
              (rescale_face_infos[t.obj_idx_].x2 - crop_x) * scale;
          rescale_face_infos[t.obj_idx_].y2 =
              (rescale_face_infos[t.obj_idx_].y2 - crop_y) * scale;

          std::shared_ptr<BasePreprocessor> preprocessor =
              landmark_detection_model->getPreprocessor();

          ImageFormat dst_image_format = ImageFormat::YUV420SP_UV;
#if defined(__BM168X__)
          dst_image_format = ImageFormat::UNKOWN;
#endif
          std::shared_ptr<BaseImage> crop_face_img =
              preprocessor->cropResize(image, crop_x, crop_y, crop_w, crop_w,
                                       dst_width, dst_height, dst_image_format);
          if (crop_face_img == nullptr) {
            LOGE("cropResize failed, track_id:%" PRIu64 ",crop:%d,%d,%dx%d",
                 t.track_id_, crop_x, crop_y, crop_w, crop_w);
            continue;
          }

          crop_face_imgs[t.track_id_] = crop_face_img;

          std::shared_ptr<ModelOutputInfo> out_data = nullptr;
          int32_t ret =
              landmark_detection_model->inference(crop_face_img, out_data);
          if (ret != 0) {
            std::cout << "landmark_detection_model process failed" << std::endl;
            assert(false);
          }
          std::shared_ptr<ModelLandmarksInfo> landmark_meta =
              std::dynamic_pointer_cast<ModelLandmarksInfo>(out_data);

          t.blurness =
              landmark_meta->attributes
                  [TDLObjectAttributeType::OBJECT_CLS_ATTRIBUTE_FACE_BLURNESS];

          if (landmark_meta->landmarks_x.size() != 5) {
            LOGE("landmark_detection_model predict failed!\n");
            LOGE("landmark_meta->landmarks_x.size(): %ld\n",
                 landmark_meta->landmarks_x.size());
            assert(false);
          }

          rescale_face_infos[t.obj_idx_].landmarks_x =
              landmark_meta->landmarks_x;
          rescale_face_infos[t.obj_idx_].landmarks_y =
              landmark_meta->landmarks_y;
          rescale_face_infos[t.obj_idx_].landmarks_score =
              landmark_meta->landmarks_score;

          for (int i = 0; i < landmark_meta->landmarks_x.size(); i++) {
            face_infos[t.obj_idx_].landmarks_x.push_back(
                landmark_meta->landmarks_x[i] / scale + crop_x);
            face_infos[t.obj_idx_].landmarks_y.push_back(
                landmark_meta->landmarks_y[i] / scale + crop_y);
          }
          face_infos[t.obj_idx_].landmarks_score =
              landmark_meta->landmarks_score;
        }
      }
    }

    frame_info->node_data_["track_results"] =
        Packet::make(track_results);  // to update track_results (blurness)
    frame_info->node_data_["rescale_face_meta"] =
        Packet::make(rescale_face_infos);
    frame_info->node_data_["face_meta"] = Packet::make(face_infos);
    frame_info->node_data_["crop_face_imgs"] = Packet::make(crop_face_imgs);

    LOGI("frame id:%" PRIu64 ", crop_face_imgs size: %d\n",
         frame_info->frame_id_, crop_face_imgs.size());
    return 0;
  };
  landmark_detection_node->setProcessFunc(lambda_func);

  if (node_config.contains("config_thresh")) {
    double thresh = node_config.at("config_thresh");
    landmark_detection_model->setModelThreshold(thresh);
  }

  return landmark_detection_node;
}

std::shared_ptr<PipelineNode> FacePetCaptureApp::getSnapshotNode(
    const nlohmann::json &node_config) {
  int vechn =
      node_config.contains("vechn") ? node_config["vechn"].get<int>() : 0;
  int encoder_mode = node_config.contains("encoder_mode")
                         ? node_config["encoder_mode"].get<int>()
                         : 1;

  std::shared_ptr<ObjectSnapshot> snapshot =
      std::make_shared<ObjectSnapshot>(vechn, encoder_mode);
  snapshot->updateConfig(node_config);
  std::shared_ptr<PipelineNode> snapshot_node =
      std::make_shared<PipelineNode>(Packet::make(snapshot));
  snapshot_node->setName("snapshot_node");

  auto lambda_func = [](PtrFrameInfo &frame_info, Packet &packet) -> int32_t {
    auto image =
        frame_info->node_data_["image"].get<std::shared_ptr<BaseImage>>();
    std::shared_ptr<ObjectSnapshot> snapshot =
        packet.get<std::shared_ptr<ObjectSnapshot>>();
    if (image == nullptr) {
      std::cout << "image is nullptr" << std::endl;
      std::vector<ObjectSnapshotInfo> snapshots;
      snapshot->getSnapshotData(snapshots, true);
      frame_info->node_data_["snapshots"] = Packet::make(snapshots);
      return -1;
    }

    std::map<uint64_t, ObjectBoxInfo> track_boxes;
    std::vector<TrackerInfo> select_track_results;
    std::map<uint64_t, float> qaulity_scores;
    std::vector<float> face_landmarks;
    const std::vector<ObjectBoxLandmarkInfo> &rescale_face_infos =
        frame_info->node_data_["rescale_face_meta"]
            .get<std::vector<ObjectBoxLandmarkInfo>>();
    const std::vector<ObjectBoxLandmarkInfo> &face_infos =
        frame_info->node_data_["face_meta"]
            .get<std::vector<ObjectBoxLandmarkInfo>>();

    const std::vector<ObjectBoxInfo> &person_infos =
        frame_info->node_data_["person_meta"].get<std::vector<ObjectBoxInfo>>();

    const std::vector<TrackerInfo> &track_results =
        frame_info->node_data_["track_results"].get<std::vector<TrackerInfo>>();
    const std::vector<float> &face_head_quality =
        frame_info->node_data_["face_head_quality"].get<std::vector<float>>();

    for (auto &t : track_results) {
      if (t.box_info_.object_type == OBJECT_TYPE_FACE) {
        select_track_results.push_back(t);

        if (t.obj_idx_ != -1) {
          ObjectBoxLandmarkInfo face_info = face_infos[t.obj_idx_];
          track_boxes[t.track_id_] =
              ObjectBoxInfo(face_info.class_id, face_info.score, face_info.x1,
                            face_info.y1, face_info.x2, face_info.y2);
          track_boxes[t.track_id_].object_type = OBJECT_TYPE_FACE;
          float vel = std::hypot(t.velocity_x_, t.velocity_y_);

          if (face_head_quality[t.obj_idx_] < 0.4 ||
              face_infos[t.obj_idx_].landmarks_score.empty() ||
              face_infos[t.obj_idx_].landmarks_score[0] < 0.4) {
            qaulity_scores[t.track_id_] = -1.0f;  // skip directly
          } else {
            std::map<std::string, float> other_info = {{"vel", vel},
                                                       {"blr", t.blurness}};

            float face_quality = ObjectQualityHelper::getFaceQuality(
                face_infos[t.obj_idx_], image->getWidth(), image->getHeight(),
                other_info);
            LOGI("track_id:%" PRIu64 ",frame_id:%" PRIu64 ",face_quality:%f\n",
                 t.track_id_, frame_info->frame_id_, face_quality);
            qaulity_scores[t.track_id_] = face_quality;
          }
        }
      } else if (snapshot->isCapturePerson()) {
        select_track_results.push_back(t);

        if (t.obj_idx_ != -1) {
          float person_quality = ObjectQualityHelper::getPersonQuality(
              person_infos[t.obj_idx_ - face_infos.size()], image->getWidth(),
              image->getHeight());
          qaulity_scores[t.track_id_] = person_quality;
          track_boxes[t.track_id_] =
              person_infos[t.obj_idx_ - face_infos.size()];
          track_boxes[t.track_id_].object_type = OBJECT_TYPE_PERSON;
        }
      }
    }

    const std::map<uint64_t, std::shared_ptr<BaseImage>> &crop_face_imgs =
        frame_info->node_data_["crop_face_imgs"]
            .get<std::map<uint64_t, std::shared_ptr<BaseImage>>>();

    std::map<std::string, Packet> other_info;
    other_info["face_landmark"] = Packet::make(rescale_face_infos);

    LOGI("to update snapshot,frame_id:%" PRIu64 ",track_boxes.size:%d\n",
         frame_info->frame_id_, track_boxes.size());

    snapshot->updateSnapshot(image, frame_info->frame_id_, track_boxes,
                             select_track_results, qaulity_scores, other_info,
                             crop_face_imgs);

    std::vector<ObjectSnapshotInfo> snapshots;
    snapshot->getSnapshotData(snapshots);

    for (auto &snapshot : snapshots) {
      LOGI("snapshot_node,frame_id:%" PRIu64 ",track_id:" PRIu64
           ",quality:%f\n",
           snapshot.snapshot_frame_id, snapshot.track_id, snapshot.quality);
    }

    frame_info->node_data_["snapshots"] = Packet::make(snapshots);

    LOGI("snapshot_node,frame_id:%" PRIu64 ",snapshots.size:%d update done\n",
         frame_info->frame_id_, snapshots.size());
    return 0;
  };
  snapshot_node->setProcessFunc(lambda_func);
  return snapshot_node;
}

std::shared_ptr<PipelineNode> FacePetCaptureApp::getFeatureExtractionNode(
    const nlohmann::json &node_config) {
  std::shared_ptr<BaseModel> feature_extraction_model = nullptr;
  if (model_map_.count("feature_extraction")) {
    feature_extraction_model = model_map_["feature_extraction"];
  } else {
    feature_extraction_model =
        TDLModelFactory::getInstance().getModel(ModelType::FEATURE_CVIFACE);
    model_map_["feature_extraction"] = feature_extraction_model;
  }
  std::shared_ptr<PipelineNode> feature_extraction_node =
      node_factory_.createModelNode(feature_extraction_model);
  feature_extraction_node->setName("feature_extraction_node");

  auto lambda_func = [](PtrFrameInfo &frame_info, Packet &packet) -> int32_t {
    std::shared_ptr<BaseModel> feature_extraction_model =
        packet.get<std::shared_ptr<BaseModel>>();

    const std::vector<ObjectSnapshotInfo> &snapshots_data =
        frame_info->node_data_["snapshots"]
            .get<std::vector<ObjectSnapshotInfo>>();

    std::vector<std::shared_ptr<BaseImage>> images = {};
    std::vector<size_t> face_snapshots_index;

    for (size_t i = 0; i < snapshots_data.size(); i++) {
      ObjectSnapshotInfo snapshot_data = snapshots_data[i];
      std::shared_ptr<BaseImage> object_image = snapshot_data.object_image;

      if (!object_image ||
          snapshot_data.object_box_info.object_type == OBJECT_TYPE_PERSON) {
        continue;
      }

      if (snapshot_data.other_info.count("landmarks") == 0) {
        printf("failed to get landmarks\n");
        assert(false);
      }

      face_snapshots_index.push_back(i);

      std::vector<float> landmarks =
          snapshot_data.other_info.at("landmarks").get<std::vector<float>>();

      float dst_landmarks[10];
      for (int i = 0; i < 5; i++) {
        dst_landmarks[2 * i] = landmarks[2 * i];
        dst_landmarks[2 * i + 1] = landmarks[2 * i + 1];
      }

      std::shared_ptr<BaseImage> face_crop = ImageFactory::alignFace(
          object_image, dst_landmarks, nullptr, 5, nullptr);
      images.push_back(face_crop);
    }

    frame_info->node_data_["align_faces"] = Packet::make(images);
    frame_info->node_data_["face_snapshots_index"] =
        Packet::make(face_snapshots_index);

    std::vector<std::shared_ptr<ModelOutputInfo>> out_data;
    if (images.size() > 0) {
      int32_t ret = feature_extraction_model->inference(images, out_data);
      if (ret != 0) {
        std::cout << "feature_extraction_model process failed" << std::endl;
        assert(false);
      }
    }

    std::map<uint64_t, std::vector<float>> features = {};

    for (size_t i = 0; i < images.size(); i++) {
      ObjectSnapshotInfo snapshot_data =
          snapshots_data[face_snapshots_index[i]];

      std::shared_ptr<ModelFeatureInfo> feature_meta =
          std::dynamic_pointer_cast<ModelFeatureInfo>(out_data[i]);

      std::vector<float> feature_vec(feature_meta->embedding_num);
      switch (feature_meta->embedding_type) {
        case TDLDataType::INT8: {
          int8_t *feature = reinterpret_cast<int8_t *>(feature_meta->embedding);
          for (int32_t j = 0; j < feature_meta->embedding_num; ++j) {
            feature_vec[j] = (float)feature[j];
          }
          break;
        }
        case TDLDataType::UINT8: {
          uint8_t *feature =
              reinterpret_cast<uint8_t *>(feature_meta->embedding);
          for (int32_t j = 0; j < feature_meta->embedding_num; ++j) {
            feature_vec[j] = (float)feature[j];
          }
          break;
        }
        case TDLDataType::FP32: {
          float *feature = reinterpret_cast<float *>(feature_meta->embedding);
          std::memcpy(feature_vec.data(), feature,
                      feature_meta->embedding_num * sizeof(float));
          break;
        }
        default:
          assert(false && "Unsupported embedding_type");
      }

      features[snapshot_data.track_id] = feature_vec;
    }

    frame_info->node_data_["features"] = Packet::make(features);
    LOGI("frame_id:%" PRIu64 ",features size:%d\n", frame_info->frame_id_,
         features.size());

    return 0;
  };
  feature_extraction_node->setProcessFunc(lambda_func);

  if (node_config.contains("config_thresh")) {
    double thresh = node_config.at("config_thresh");
    feature_extraction_model->setModelThreshold(thresh);
  }

  return feature_extraction_node;
}

std::shared_ptr<PipelineNode> FacePetCaptureApp::getFaceAttributeNode(
    const nlohmann::json &node_config) {
  // 配置里没有 face_attribute_node 时 get_config 返回 null，直接 value() 会抛
  // json type_error，这里统一按空对象处理
  const nlohmann::json cfg =
      node_config.is_null() ? nlohmann::json::object() : node_config;

  // 情绪模型可选：attribute(默认，112 四属性) / hse_b0(224 纯情绪)
  const std::string emotion_model_name =
      cfg.value("emotion_model", std::string("attribute"));
  ModelType emotion_model_type =
      ModelType::CLS_ATTRIBUTE_GENDER_AGE_GLASS_EMOTION;
  int align_size = 112;
  if (emotion_model_name == "hse_b0") {
    emotion_model_type = ModelType::CLS_EMOTION_HSE_B0;
    align_size = 224;
  }
  align_size = cfg.value("align_size", align_size);
  if (align_size <= 0) {
    align_size = 112;
  }

  std::shared_ptr<BaseModel> face_attribute_model = nullptr;
  if (model_map_.count("face_attribute")) {
    face_attribute_model = model_map_["face_attribute"];
  } else {
    face_attribute_model =
        TDLModelFactory::getInstance().getModel(emotion_model_type);
    model_map_["face_attribute"] = face_attribute_model;
  }
  std::shared_ptr<PipelineNode> face_attribute_node =
      node_factory_.createModelNode(face_attribute_model);
  face_attribute_node->setName("face_attribute_node");

  bool per_frame = cfg.value("per_frame", false);
  int run_interval = cfg.value("run_interval", 2);
  if (run_interval < 1) {
    run_interval = 1;
  }
  int max_faces = cfg.value("max_faces", 3);
  if (max_faces < 1) {
    max_faces = 1;
  }
  // 表情平滑：最近 smooth_window 次推理里，同一类别达到 min_votes 票才切换
  int smooth_window = cfg.value("smooth_window", 5);
  if (smooth_window < 1) {
    smooth_window = 1;
  }
  int min_votes = cfg.value("min_votes", 4);
  if (min_votes < 1) {
    min_votes = 1;
  }
  if (min_votes > smooth_window) {
    min_votes = smooth_window;
  }

  if (per_frame) {
    // 逐帧表情模式：直接消费关键点节点产出的裁剪图，不依赖快照/特征节点。
    // 每 run_interval 帧推理一次，跳过的帧沿用上一次结果；
    // 滑动窗口多数票平滑：最近 smooth_window 次推理中同一类达到 min_votes
    // 票才更新显示类别。
    auto state = std::make_shared<FaceEmotionState>();
    auto lambda_func = [state, run_interval, max_faces, align_size,
                        smooth_window, min_votes](PtrFrameInfo &frame_info,
                                                  Packet &packet) -> int32_t {
      std::shared_ptr<BaseModel> face_attribute_model =
          packet.get<std::shared_ptr<BaseModel>>();
      auto image =
          frame_info->node_data_["image"].get<std::shared_ptr<BaseImage>>();
      if (image == nullptr) {
        std::cout << "image is nullptr" << std::endl;
        return -1;
      }

      if (frame_info->frame_id_ % static_cast<uint64_t>(run_interval) != 0) {
        frame_info->node_data_["face_emotion"] = Packet::make(state->published);
        return 0;
      }

      const std::vector<TrackerInfo> &track_results =
          frame_info->node_data_["track_results"]
              .get<std::vector<TrackerInfo>>();
      const std::vector<ObjectBoxLandmarkInfo> &face_infos =
          frame_info->node_data_["face_meta"]
              .get<std::vector<ObjectBoxLandmarkInfo>>();
      const std::vector<ObjectBoxLandmarkInfo> &rescale_face_infos =
          frame_info->node_data_["rescale_face_meta"]
              .get<std::vector<ObjectBoxLandmarkInfo>>();
      const std::map<uint64_t, std::shared_ptr<BaseImage>> &crop_face_imgs =
          frame_info->node_data_["crop_face_imgs"]
              .get<std::map<uint64_t, std::shared_ptr<BaseImage>>>();

      struct FaceCandidate {
        uint64_t track_id;
        int obj_idx;
        float area;
      };
      std::vector<FaceCandidate> candidates;
      for (const auto &t : track_results) {
        if (t.box_info_.object_type != TDLObjectType::OBJECT_TYPE_FACE) {
          continue;
        }
        if (t.obj_idx_ < 0 ||
            t.obj_idx_ >= static_cast<int>(rescale_face_infos.size()) ||
            t.obj_idx_ >= static_cast<int>(face_infos.size())) {
          continue;
        }
        if (crop_face_imgs.count(t.track_id_) == 0 ||
            crop_face_imgs.at(t.track_id_) == nullptr) {
          continue;
        }
        const ObjectBoxLandmarkInfo &landmark_info =
            rescale_face_infos[t.obj_idx_];
        if (landmark_info.landmarks_x.size() != 5 ||
            landmark_info.landmarks_y.size() != 5) {
          continue;
        }
        const ObjectBoxLandmarkInfo &box = face_infos[t.obj_idx_];
        candidates.push_back(
            {t.track_id_, t.obj_idx_, (box.x2 - box.x1) * (box.y2 - box.y1)});
      }

      // 只保留画面中面积最大的 max_faces 张脸
      std::sort(candidates.begin(), candidates.end(),
                [](const FaceCandidate &a, const FaceCandidate &b) {
                  return a.area > b.area;
                });
      if (candidates.size() > static_cast<size_t>(max_faces)) {
        candidates.resize(max_faces);
      }

      std::vector<std::shared_ptr<BaseImage>> images;
      std::vector<uint64_t> track_ids;
      for (const auto &candidate : candidates) {
        const ObjectBoxLandmarkInfo &landmark_info =
            rescale_face_infos[candidate.obj_idx];
        float dst_landmarks[10];
        for (int i = 0; i < 5; i++) {
          dst_landmarks[2 * i] = landmark_info.landmarks_x[i];
          dst_landmarks[2 * i + 1] = landmark_info.landmarks_y[i];
        }
        std::shared_ptr<BaseImage> aligned_face = ImageFactory::alignFace(
            crop_face_imgs.at(candidate.track_id), dst_landmarks, nullptr, 5,
            nullptr, align_size);
        if (aligned_face == nullptr) {
          continue;
        }
        images.push_back(aligned_face);
        track_ids.push_back(candidate.track_id);
      }

      std::vector<std::shared_ptr<ModelOutputInfo>> out_data;
      if (images.size() > 0) {
        int32_t ret = face_attribute_model->inference(images, out_data);
        if (ret != 0) {
          LOGE("face_attribute_model process failed");
          return -1;
        }
      }

      for (size_t i = 0; i < out_data.size() && i < track_ids.size(); i++) {
        std::shared_ptr<ModelAttributeInfo> face_att_meta =
            std::dynamic_pointer_cast<ModelAttributeInfo>(out_data[i]);
        if (face_att_meta == nullptr) {
          continue;
        }
        int raw_emotion = static_cast<int>(
            face_att_meta->attributes
                [TDLObjectAttributeType::OBJECT_ATTRIBUTE_HUMAN_EMOTION]);
        uint64_t track_id = track_ids[i];
        state->last_seen[track_id] = frame_info->frame_id_;

        // 滑动窗口多数票：窗口内同一类别达到 min_votes 才发布，
        // 避免单帧抖动导致标签来回跳
        std::deque<int> &history = state->history[track_id];
        history.push_back(raw_emotion);
        while (history.size() > static_cast<size_t>(smooth_window)) {
          history.pop_front();
        }
        int votes[7] = {0};
        for (int value : history) {
          if (value >= 0 && value < 7) {
            votes[value]++;
          }
        }
        int best_class = -1;
        int best_count = 0;
        for (int c = 0; c < 7; c++) {
          if (votes[c] > best_count) {
            best_count = votes[c];
            best_class = c;
          }
        }
        if (best_class >= 0 &&
            history.size() >= static_cast<size_t>(min_votes) &&
            best_count >= min_votes) {
          state->published[track_id] = best_class;
        }
      }

      // 清理长时间未出现的 track，避免 ID 复用后显示旧表情
      for (auto iter = state->last_seen.begin();
           iter != state->last_seen.end();) {
        if (frame_info->frame_id_ > iter->second &&
            frame_info->frame_id_ - iter->second > 60) {
          state->published.erase(iter->first);
          state->history.erase(iter->first);
          iter = state->last_seen.erase(iter);
        } else {
          iter++;
        }
      }

      frame_info->node_data_["face_emotion"] = Packet::make(state->published);
      return 0;
    };

    face_attribute_node->setProcessFunc(lambda_func);
  } else {
    auto lambda_func = [](PtrFrameInfo &frame_info, Packet &packet) -> int32_t {
      std::shared_ptr<BaseModel> face_attribute_model =
          packet.get<std::shared_ptr<BaseModel>>();
      auto images = frame_info->node_data_["align_faces"]
                        .get<std::vector<std::shared_ptr<BaseImage>>>();

      const std::vector<ObjectSnapshotInfo> &snapshots_data =
          frame_info->node_data_["snapshots"]
              .get<std::vector<ObjectSnapshotInfo>>();

      const std::vector<size_t> &face_snapshots_index =
          frame_info->node_data_["face_snapshots_index"]
              .get<std::vector<size_t>>();

      std::vector<std::shared_ptr<ModelOutputInfo>> out_data;
      if (images.size() > 0) {
        int32_t ret = face_attribute_model->inference(images, out_data);
        if (ret != 0) {
          std::cout << "feature_extraction_model process failed" << std::endl;
          assert(false);
        }
      }

      std::map<uint64_t, std::map<TDLObjectAttributeType, float>>
          face_attributes;

      for (size_t i = 0; i < images.size(); i++) {
        std::shared_ptr<ModelAttributeInfo> face_att_meta =
            std::dynamic_pointer_cast<ModelAttributeInfo>(out_data[i]);

        face_attributes[snapshots_data[face_snapshots_index[i]].track_id] =
            face_att_meta->attributes;
      }

      frame_info->node_data_["face_attributes"] = Packet::make(face_attributes);
      return 0;
    };

    face_attribute_node->setProcessFunc(lambda_func);
  }

  if (node_config.contains("config_thresh")) {
    double thresh = node_config.at("config_thresh");
    face_attribute_model->setModelThreshold(thresh);
  }

  return face_attribute_node;
}

std::shared_ptr<PipelineNode> FacePetCaptureApp::getClipImageFeatureNode(
    const nlohmann::json &node_config) {
  std::shared_ptr<BaseModel> image_feature_model = nullptr;
  if (model_map_.count("clip_image_feature_extraction")) {
    image_feature_model = model_map_["clip_image_feature_extraction"];
  } else {
    image_feature_model = TDLModelFactory::getInstance().getModel(
        ModelType::FEATURE_MOBILECLIP2_IMG);
    model_map_["clip_image_feature_extraction"] = image_feature_model;
  }
  std::shared_ptr<PipelineNode> image_feature_node =
      node_factory_.createModelNode(image_feature_model);
  image_feature_node->setName("clip_image_feature_node");

  auto lambda_func = [](PtrFrameInfo &frame_info, Packet &packet) -> int32_t {
    std::shared_ptr<BaseModel> image_feature_model =
        packet.get<std::shared_ptr<BaseModel>>();
    const std::vector<ObjectSnapshotInfo> &snapshots_data =
        frame_info->node_data_["snapshots"]
            .get<std::vector<ObjectSnapshotInfo>>();

    std::vector<std::shared_ptr<BaseImage>> images;
    std::vector<size_t> person_snapshots_index;

    // 筛选出人物类型的快照
    for (size_t i = 0; i < snapshots_data.size(); ++i) {
      const auto &snapshot = snapshots_data[i];
      if (snapshot.object_box_info.object_type == OBJECT_TYPE_PERSON &&
          snapshot.object_image) {
        images.push_back(snapshot.object_image);
        person_snapshots_index.push_back(i);
      }
    }

    // 批量推理提取特征
    std::vector<std::shared_ptr<ModelOutputInfo>> out_data;
    if (!images.empty()) {
      int32_t ret = image_feature_model->inference(images, out_data);
      if (ret != 0) {
        LOGE("image feature extraction inference failed");
        return -1;
      }
    }

    // 获取现有特征字典并添加人物特征
    auto features = frame_info->node_data_["features"]
                        .get<std::map<uint64_t, std::vector<float>>>();

    for (size_t i = 0; i < out_data.size(); ++i) {
      auto feature_meta =
          std::dynamic_pointer_cast<ModelFeatureInfo>(out_data[i]);
      if (!feature_meta) continue;

      std::vector<float> feature_vec(feature_meta->embedding_num);
      // 处理不同数据类型的特征
      switch (feature_meta->embedding_type) {
        case TDLDataType::FP32: {
          float *feature = reinterpret_cast<float *>(feature_meta->embedding);
          std::memcpy(feature_vec.data(), feature,
                      feature_meta->embedding_num * sizeof(float));
          break;
        }
        case TDLDataType::INT8: {
          int8_t *feature = reinterpret_cast<int8_t *>(feature_meta->embedding);
          for (int32_t j = 0; j < feature_meta->embedding_num; ++j) {
            feature_vec[j] = static_cast<float>(feature[j]);
          }
          break;
        }
        default:
          LOGE("unsupported embedding type");
          continue;
      }

      // 特征归一化
      CommonUtils::normalize(feature_vec);

      // 添加到特征字典
      uint64_t track_id = snapshots_data[person_snapshots_index[i]].track_id;
      features[track_id] = feature_vec;
    }

    frame_info->node_data_["features"] = Packet::make(features);
    LOGI("frame_id:%" PRIu64 ",features size:%d\n", frame_info->frame_id_,
         features.size());

    return 0;
  };
  image_feature_node->setProcessFunc(lambda_func);

  if (node_config.contains("config_thresh")) {
    double thresh = node_config.at("config_thresh");
    image_feature_model->setModelThreshold(thresh);
  }

  return image_feature_node;
}

std::shared_ptr<PipelineNode> FacePetCaptureApp::getResizeImageNode(
    const nlohmann::json &node_config) {
  std::shared_ptr<BasePreprocessor> preprocessor =
      PreprocessorFactory::createPreprocessor(InferencePlatform::AUTOMATIC);
  if (preprocessor == nullptr) {
    LOGE("preprocessor is nullptr");
    assert(false);
  }

  std::shared_ptr<PipelineNode> resize_node =
      std::make_shared<PipelineNode>(Packet::make(preprocessor));
  resize_node->setName("resize_image_node");

  if (!node_config.contains("resize_width") ||
      !node_config.contains("resize_height")) {
    LOGE("resize_image_node resize_width or resize_height is not found");
    assert(false);
  }

  int resize_width = node_config.at("resize_width").get<int>();
  int resize_height = node_config.at("resize_height").get<int>();

  auto lambda_func = [resize_width, resize_height](PtrFrameInfo &frame_info,
                                                   Packet &packet) -> int32_t {
    auto image =
        frame_info->node_data_["image"].get<std::shared_ptr<BaseImage>>();
    if (image == nullptr) {
      std::cout << "image is nullptr" << std::endl;
      return -1;
    }

    // 获取预处理对象
    std::shared_ptr<BasePreprocessor> preprocessor =
        packet.get<std::shared_ptr<BasePreprocessor>>();

    ImageFormat dst_image_format = ImageFormat::YUV420SP_UV;
#if defined(__BM168X__)
    dst_image_format = ImageFormat::UNKOWN;
#endif

    // 不裁剪，直接缩放整个图像
    std::shared_ptr<BaseImage> resized_image =
        preprocessor->cropResize(image, 0, 0,         // 从(0,0)开始
                                 image->getWidth(),   // 原始宽度
                                 image->getHeight(),  // 原始高度
                                 resize_width,        // 目标宽度
                                 resize_height,       // 目标高度
                                 dst_image_format     // 保持原格式
        );

    // 更新frame_info中的图像
    frame_info->node_data_["image"] = Packet::make(resized_image);
    frame_info->node_data_["source_width"] = Packet::make(image->getWidth());
    frame_info->node_data_["source_height"] = Packet::make(image->getHeight());
    frame_info->frame_width = resize_width;
    frame_info->frame_height = resize_height;

    LOGI("Resized image from %dx%d to %dx%d\n", image->getWidth(),
         image->getHeight(), resize_width, resize_height);

    return 0;
  };

  resize_node->setProcessFunc(lambda_func);
  return resize_node;
}
