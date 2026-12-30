#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image
from geometry_msgs.msg import PointStamped, Point32
from geometry_msgs.msg import PolygonStamped
from cv_bridge import CvBridge
import cv2
import numpy as np
import time
from typing import List, Dict, Optional, Tuple
from collections import deque
import copy
import os

from ament_index_python.packages import get_package_share_directory

from .yolov8_segment_model import YOLOv8_Seg
from .BOTSort_rdk import BOTSORT, OSNetReID


class TrackedTarget:
    """跟踪目标信息类"""
    # 仅用于 ReID 特征质量筛选，不改变跟踪框或跟踪器的关联。
    FEATURE_BORDER_RATIO = 0.02       # 距图像边缘小于宽/高的 2% 时不采样
    FEATURE_MIN_CROP_COVERAGE = 0.85  # 跟踪裁剪框覆盖检测框的最小比例
    FEATURE_MIN_SIZE_RATIO = 0.72     # 宽或高低于平滑参考尺寸的比例
    FEATURE_MIN_AREA_RATIO = 0.65     # 面积低于平滑参考面积的比例
    FEATURE_SIZE_TAU = 0.6            # 框宽高指数平滑时间常数（秒）
    FEATURE_WINDOW = 0.35           # 保存时从最近有效样本中选择（秒）
    FEATURE_REBASE_SECONDS = 1.5     # 非边缘尺寸持续稳定后允许适应新尺度

    __slots__ = ('track_id', 'bbox', 'feature', 'height_pixels', 'reid_height_pixels',
                 'first_seen_time', 'last_seen_time', 'last_update_time', 'lost_frames',
                 'is_recovered', 'is_switched', 'original_track_id', 'recovery_time',
                 'update_paused', 'feature_history', 'last_feature_save_time',
                 'feature_save_interval', 'feature_history_size', 'pad_color',
                 '_feature_size', '_feature_size_time',
                 '_feature_candidates', '_last_sample_time', '_pending_size',
                 '_pending_since', '_pending_time')

    def __init__(self, track_id: int, bbox: List[float], feature: np.ndarray,
                 height_pixels: float, timestamp: float,
                 feature_history_size: int = 5, feature_save_interval: float = 1.0,
                 pad_color=(128, 128, 128), frame_shape=None, detection_bbox=None):
        self.track_id = track_id
        self.bbox = bbox
        self.feature = None
        self.height_pixels = height_pixels
        self.reid_height_pixels: Optional[float] = None  # 首次通过特征筛选后才有可信高度
        self.first_seen_time = timestamp
        self.last_seen_time = timestamp
        self.last_update_time = timestamp
        self.lost_frames = 0
        self.is_recovered = False
        self.is_switched = False
        self.original_track_id = track_id
        self.recovery_time = None
        self.update_paused = False
        self.pad_color = tuple(pad_color)

        self.feature_save_interval = feature_save_interval
        self.feature_history_size = feature_history_size
        self.feature_history: deque = deque(maxlen=feature_history_size)
        self.last_feature_save_time = timestamp
        self._feature_size = None
        self._feature_size_time = None
        self._feature_candidates = deque(maxlen=32)
        self._last_sample_time = float('-inf')
        self._pending_size = None
        self._pending_since = None
        self._pending_time = None
        self._observe_feature(feature, bbox, timestamp, frame_shape, detection_bbox)

    def update(self, bbox: List[float], feature: np.ndarray, height_pixels: float,
               timestamp: float, frame_shape=None, detection_bbox=None):
        self.bbox = bbox
        self.height_pixels = height_pixels
        self.last_seen_time = timestamp
        self.last_update_time = timestamp
        self.lost_frames = 0
        self.is_recovered = False
        self._observe_feature(feature, bbox, timestamp, frame_shape, detection_bbox)

    def _clear_pending_size(self):
        self._pending_size = None
        self._pending_since = None
        self._pending_time = None

    def _feature_geometry_quality(self, crop_bbox, detection_bbox, frame_shape, timestamp):
        """检查真实裁剪框和检测框，只对可信尺寸更新平滑参考。"""
        if frame_shape is None or detection_bbox is None or len(detection_bbox) != 4:
            self._clear_pending_size()
            return None
        h, w = frame_shape[:2]
        if h <= 0 or w <= 0:
            self._clear_pending_size()
            return None
        crop = np.asarray(crop_bbox, dtype=np.float64)
        det = np.asarray(detection_bbox, dtype=np.float64)
        if (crop.shape != (4,) or det.shape != (4,) or
                not np.all(np.isfinite(crop)) or not np.all(np.isfinite(det))):
            self._clear_pending_size()
            return None
        mx, my = w * self.FEATURE_BORDER_RATIO, h * self.FEATURE_BORDER_RATIO
        for box in (crop, det):
            x1, y1, x2, y2 = box
            if x1 <= mx or y1 <= my or x2 >= w - mx or y2 >= h - my or x2 <= x1 or y2 <= y1:
                self._clear_pending_size()
                return None

        dw, dh = det[2] - det[0], det[3] - det[1]
        iw = max(0.0, min(crop[2], det[2]) - max(crop[0], det[0]))
        ih = max(0.0, min(crop[3], det[3]) - max(crop[1], det[1]))
        coverage = (iw * ih) / (dw * dh)
        if coverage < self.FEATURE_MIN_CROP_COVERAGE:
            self._clear_pending_size()
            return None

        size = np.array([dw, dh], dtype=np.float64)
        if self._feature_size is None:
            self._feature_size = size
            self._feature_size_time = timestamp
            self._clear_pending_size()
            return float(coverage)

        ratios = size / self._feature_size
        area_ratio = float(np.prod(ratios))
        if float(np.min(ratios)) < self.FEATURE_MIN_SIZE_RATIO or area_ratio < self.FEATURE_MIN_AREA_RATIO:
            # 突然缩小先拒绝。持续位于画面内且尺寸稳定时，允许重新适应距离变化。
            if (self._pending_size is None or timestamp < self._pending_time or
                    timestamp - self._pending_time > 0.5 or
                    np.max(np.abs(size / self._pending_size - 1.0)) > 0.12):
                self._pending_size = size.copy()
                self._pending_since = timestamp
            else:
                self._pending_size = 0.8 * self._pending_size + 0.2 * size
            self._pending_time = timestamp
            if timestamp - self._pending_since < self.FEATURE_REBASE_SECONDS:
                return None
            self._feature_size = self._pending_size.copy()
            self._feature_size_time = timestamp
            self._clear_pending_size()
            return float(coverage)

        self._clear_pending_size()
        quality = float(coverage * min(1.0, float(np.min(ratios))))
        dt = max(0.0, min(timestamp - self._feature_size_time, 0.25))
        alpha = 1.0 - np.exp(-dt / self.FEATURE_SIZE_TAU)
        self._feature_size = (1.0 - alpha) * self._feature_size + alpha * size
        self._feature_size_time = timestamp
        return quality

    def _observe_feature(self, feature, bbox, timestamp, frame_shape, detection_bbox):
        valid = (feature is not None and np.all(np.isfinite(feature)) and
                 np.linalg.norm(feature) > 1e-8)
        if valid:
            quality = self._feature_geometry_quality(bbox, detection_bbox, frame_shape, timestamp)
            if quality is not None:
                # 可信高度跟随最新合格特征更新，和候选框一样取跟踪框的像素高度。
                self.feature = feature.copy()
                self.reid_height_pixels = self.height_pixels
                if self._feature_candidates and timestamp < self._feature_candidates[-1][0]:
                    self._feature_candidates.clear()
                if self._feature_candidates and timestamp == self._feature_candidates[-1][0]:
                    self._feature_candidates.pop()
                self._feature_candidates.append((timestamp, quality, feature.copy()))
        else:
            self._clear_pending_size()
        self._maybe_save_feature(timestamp)

    def _maybe_save_feature(self, timestamp: float):
        # 只保留短窗口内的实际观测，不用平滑框虚构图像中缺失的部分。
        while self._feature_candidates and (
                timestamp < self._feature_candidates[0][0] or
                timestamp - self._feature_candidates[0][0] > self.FEATURE_WINDOW):
            self._feature_candidates.popleft()
        if self.feature_history and timestamp - self.last_feature_save_time < self.feature_save_interval:
            return
        candidates = [c for c in self._feature_candidates if c[0] > self._last_sample_time]
        if not candidates:
            return
        sample_time, _, feature = max(candidates, key=lambda c: (c[1], c[0]))
        self.feature_history.append(feature.copy())
        self.last_feature_save_time = timestamp
        self._last_sample_time = sample_time

    def mark_lost(self):
        self.lost_frames += 1
        self.update_paused = True
        self.recovery_time = None

    def mark_recovered(self, timestamp: float):
        self.is_recovered = True
        self.lost_frames = 0
        self.recovery_time = None
        self.update_paused = False

    def switch_to_new_id(self, new_track_id: int):
        self.is_switched = True
        self.track_id = new_track_id

    def get_smoothed_feature(self) -> Optional[np.ndarray]:
        """保留方法，不再被找回逻辑调用"""
        if not self.feature_history:
            return self.feature if self.feature is not None and np.any(self.feature) else None
        stacked = np.stack(list(self.feature_history), axis=0).astype(np.float32)
        mean_feat = np.mean(stacked, axis=0)
        norm = np.linalg.norm(mean_feat)
        if norm > 1e-8:
            mean_feat = mean_feat / norm
        return mean_feat.astype(np.float32)

    def top3_mean_similarity(self, sims: np.ndarray) -> float:
        """降序取最高 3 个（不足 3 个取全部）求平均"""
        if sims.size == 0:
            return 0.0
        k = min(3, len(sims))
        topk = np.sort(sims)[::-1][:k]
        return float(np.mean(topk))

    def get_recent_features(self, k: int = 4) -> list:
        """取最近 k 个历史特征（旧→新顺序）"""
        if not self.feature_history:
            if self.feature is not None and np.any(self.feature):
                return [self.feature]
            return []
        hist = list(self.feature_history)
        return hist[-k:] if len(hist) > k else hist

    def _filter_outliers(self, features: list, median_sim_thresh: float = 0.5) -> list:
        """用中位数特征剔除离群特征"""
        if len(features) <= 2:
            return features
        stacked = np.stack(features, axis=0).astype(np.float32)
        median_feat = np.median(stacked, axis=0)
        mn = np.linalg.norm(median_feat)
        if mn < 1e-8:
            return features
        median_feat = median_feat / mn
        kept = []
        for f in features:
            fn = np.linalg.norm(f)
            if fn < 1e-8:
                continue
            sim = float(np.dot(f, median_feat) / (fn * mn + 1e-8))
            if sim >= median_sim_thresh:
                kept.append(f)
        return kept if len(kept) >= 2 else features


class YOLOv8SegROSNode(Node):
    def __init__(self):
        super().__init__('yolov8_hand_track_node')

        self._declare_parameters()
        self._get_parameters()

        self.min_process_interval = 1.0 / self.max_processing_fps if self.max_processing_fps > 0 else 0.0
        self.last_process_time = time.time()

        self._initialize_components()
        self._initialize_variables()

        self.get_logger().info("YOLOv8 Seg Track Node initialized (center-3s lock + ReID recovery)")
        self.print_parameters()

    def _resolve_model_path(self, p: str) -> str:
        if not p:
            return p
        if os.path.isabs(p):
            return p
        pkg_share = get_package_share_directory('yolov8_segment')
        return os.path.join(pkg_share, p)

    def _declare_parameters(self):
        self.declare_parameter('model_path', '')
        self.declare_parameter('conf_threshold', 0.3)
        self.declare_parameter('iou_threshold', 0.45)
        self.declare_parameter('max_processing_fps', 15)
        self.declare_parameter('tracking_protection_time', 5.0)
        self.declare_parameter('reid_similarity_threshold', 0.87)
        self.declare_parameter('height_change_threshold', 0.15)
        self.declare_parameter('lost_timeout_threshold', 10.0)
        self.declare_parameter('reid_model_path', 'osnet_x1_0_128x256_nv12.bin')
        # ★ 新增：ReID 预处理模式 native / dataset / adaptive
        self.declare_parameter('reid_preprocess_mode', 'native')
        self.declare_parameter('min_mask_points', 10)
        self.declare_parameter('center_rect_width_ratio', 0.3)
        self.declare_parameter('center_confirm_time', 3.0)
        self.declare_parameter('draw_center_zone', True)
        self.declare_parameter('mask_alpha', 0.3)
        self.declare_parameter('draw_detections', False)
        self.declare_parameter('input_encoding', 'nv12')
        self.declare_parameter('track_cleanup_age', 5.0)
        self.declare_parameter('input_topic', '/camera_58/image_raw')
        self.declare_parameter('enable_visualization', True)
        self.declare_parameter('visual_publish_width', 640)
        self.declare_parameter('visual_encoding', 'rgb8')
        self.declare_parameter('lost_frame_skip_height_threshold', 5)
        self.declare_parameter('feature_history_size', 5)
        self.declare_parameter('feature_save_interval', 1.0)
        # ★ max + top3avg 双门限参数（基于新交叉分析报告）
        self.declare_parameter('reid_max_similarity_threshold', 0.85)
        self.declare_parameter('reid_top3_avg_threshold', 0.81)
        self.declare_parameter('reid_recent_feature_k', 4)
        self.declare_parameter('reid_outlier_median_thresh', 0.5)
        self.declare_parameter('reid_soft_height_threshold', 0.35)

    def _get_parameters(self):
        self.model_path = self._resolve_model_path(self.get_parameter('model_path').value)
        self.conf_threshold = self.get_parameter('conf_threshold').value
        self.iou_threshold = self.get_parameter('iou_threshold').value
        self.max_processing_fps = self.get_parameter('max_processing_fps').value
        self.tracking_protection_time = self.get_parameter('tracking_protection_time').value
        self.reid_similarity_threshold = self.get_parameter('reid_similarity_threshold').value
        self.height_change_threshold = self.get_parameter('height_change_threshold').value
        self.lost_timeout_threshold = self.get_parameter('lost_timeout_threshold').value
        self.reid_preprocess_mode = self.get_parameter('reid_preprocess_mode').value
        self.min_mask_points = self.get_parameter('min_mask_points').value
        self.center_rect_width_ratio = self.get_parameter('center_rect_width_ratio').value
        self.center_confirm_time = self.get_parameter('center_confirm_time').value
        self.draw_center_zone = self.get_parameter('draw_center_zone').value
        self.mask_alpha = self.get_parameter('mask_alpha').value
        self.draw_detections = self.get_parameter('draw_detections').value
        self.input_encoding = self.get_parameter('input_encoding').value
        self.track_cleanup_age = self.get_parameter('track_cleanup_age').value
        self.input_topic = self.get_parameter('input_topic').value
        self.enable_visualization = self.get_parameter('enable_visualization').value
        self.visual_publish_width = self.get_parameter('visual_publish_width').value
        self.visual_encoding = self.get_parameter('visual_encoding').value
        self.lost_frame_skip_height_threshold = self.get_parameter('lost_frame_skip_height_threshold').value
        self.feature_history_size = self.get_parameter('feature_history_size').value
        self.feature_save_interval = self.get_parameter('feature_save_interval').value
        self.reid_max_similarity_threshold = self.get_parameter('reid_max_similarity_threshold').value
        self.reid_top3_avg_threshold = self.get_parameter('reid_top3_avg_threshold').value
        self.reid_recent_feature_k = self.get_parameter('reid_recent_feature_k').value
        self.reid_outlier_median_thresh = self.get_parameter('reid_outlier_median_thresh').value
        self.reid_soft_height_threshold = self.get_parameter('reid_soft_height_threshold').value

    def print_parameters(self):
        self.get_logger().info("===== 参数配置信息 =====")
        self.get_logger().info(f"置信度阈值: {self.conf_threshold}")
        self.get_logger().info(f"IoU阈值: {self.iou_threshold}")
        self.get_logger().info(f"最大处理帧率: {self.max_processing_fps}FPS")
        self.get_logger().info(f"跟踪保护时间: {self.tracking_protection_time}s")
        self.get_logger().info(f"ReID预处理模式: {self.reid_preprocess_mode}")
        self.get_logger().info(f"ReID单值阈值(<=5帧): {self.reid_similarity_threshold}")
        self.get_logger().info(f"ReID max门限(>5帧): {self.reid_max_similarity_threshold}")
        self.get_logger().info(f"ReID top3avg门限(>5帧): {self.reid_top3_avg_threshold}")
        self.get_logger().info(f"取最近历史特征数: {self.reid_recent_feature_k}")
        self.get_logger().info(f"离群剔除中位阈值: {self.reid_outlier_median_thresh}")
        self.get_logger().info(f"软高度约束阈值: {self.reid_soft_height_threshold}")
        self.get_logger().info(f"高度变化阈值(<=5帧): {self.height_change_threshold}")
        self.get_logger().info(f"丢失超时阈值: {self.lost_timeout_threshold}s")
        self.get_logger().info(f"中心锁定确认时间: {self.center_confirm_time}s")
        self.get_logger().info(f"中心区域宽度比例: {self.center_rect_width_ratio}")
        self.get_logger().info(f"输入话题: {self.input_topic} ({self.input_encoding})")
        self.get_logger().info(f"可视化: {self.enable_visualization} | 宽={self.visual_publish_width} | 编码={self.visual_encoding}")
        self.get_logger().info(f"丢失帧数跳过高度过滤阈值: {self.lost_frame_skip_height_threshold}帧")
        self.get_logger().info(f"特征历史队列长度: {self.feature_history_size}")
        self.get_logger().info(f"特征保存间隔: {self.feature_save_interval}s")
        self.get_logger().info("=========================")

    def _initialize_components(self):
        reid_model_path = self._resolve_model_path(self.get_parameter('reid_model_path').value)

        self.model = YOLOv8_Seg(self.model_path, self.conf_threshold, self.iou_threshold)
        self.get_logger().info(f"yolo_seg模型加载成功: {self.model_path}")

        self.reid_encoder = None
        try:
            self.reid_encoder = OSNetReID(
                reid_model_path,
                input_size=(128, 256),
                preprocess_mode=self.reid_preprocess_mode
            )
            self.get_logger().info(
                f"ReID模型加载成功: {reid_model_path} | mode={self.reid_preprocess_mode}"
            )
        except Exception as e:
            self.get_logger().error(f"ReID模型加载失败: {e}")

        tracker_args = {
            'track_high_thresh': 0.25,
            'track_low_thresh': 0.1,
            'new_track_thresh': 0.25,
            'track_buffer': 10,
            'match_thresh': 0.68,
            'fuse_score': False,
            'gmc_method': 'sparseOptFlow',
            'proximity_thresh': 0.5,
            'appearance_thresh': 0.7,
            'with_reid': False,
            'reid_model_path': reid_model_path
        }
        self.tracker = BOTSORT(tracker_args)

        self.bridge = CvBridge()

        image_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        self.image_sub = self.create_subscription(
            Image, self.input_topic, self.image_callback, image_qos)

        if self.enable_visualization:
            self.detect_pose_pub = self.create_publisher(Image, 'seg_track/combined', image_qos)
        else:
            self.detect_pose_pub = None

        self.track_box_pub = self.create_publisher(PolygonStamped, 'seg_track/track_box', 10)
        self.contour_pub = self.create_publisher(PolygonStamped, 'seg_track/contours', 10)

    def _initialize_variables(self):
        self.tracked_persons: Dict[int, Dict] = {}
        self.current_tracking_id = None
        self.tracked_targets: Dict[int, TrackedTarget] = {}
        self.target_lost_time: Optional[float] = None
        self.last_lock_time: Optional[float] = None
        self.lock_fixed = False
        self.lost_frame_count: int = 0
        self.center_candidates: Dict[int, float] = {}
        self.center_half_width = 0.0
        self._frame_contours: Dict[int, np.ndarray] = {}
        self.person_class_id = 0

    def calculate_iou(self, box1, box2):
        x1_1, y1_1, x2_1, y2_1 = box1
        x1_2, y1_2, x2_2, y2_2 = box2
        inter_x1 = max(x1_1, x1_2)
        inter_y1 = max(y1_1, y1_2)
        inter_x2 = min(x2_1, x2_2)
        inter_y2 = min(y2_1, y2_2)
        inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union_area = area1 + area2 - inter_area
        return inter_area / union_area if union_area > 0 else 0

    def extract_contour(self, mc, corp, protos, original_h, original_w):
        x1_c = max(0, min(int(corp[0]), 160))
        y1_c = max(0, min(int(corp[1]), 160))
        x2_c = max(0, min(int(corp[2]), 160))
        y2_c = max(0, min(int(corp[3]), 160))
        region_h = y2_c - y1_c
        region_w = x2_c - x1_c
        if region_h <= 0 or region_w <= 0:
            return None
        corp_region = protos[y1_c:y2_c, x1_c:x2_c, :]
        if corp_region.size == 0:
            return None
        mask_region_flat = corp_region.reshape(-1, 32)
        mask_flat = np.dot(mask_region_flat, mc) > 0.0
        mask = mask_flat.reshape(region_h, region_w)
        mask_points = np.column_stack(np.where(mask))
        if len(mask_points) < self.min_mask_points:
            return None
        points_160_global = mask_points.copy()
        points_160_global[:, 1] += x1_c
        points_160_global[:, 0] += y1_c
        mask_160 = np.zeros((160, 160), dtype=np.uint8)
        mask_160[points_160_global[:, 0], points_160_global[:, 1]] = 255
        contours, _ = cv2.findContours(mask_160, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        largest = max(contours, key=cv2.contourArea)
        scale_x = original_w / 160.0
        scale_y = original_h / 160.0
        contour_orig = (largest * np.array([scale_x, scale_y], dtype=np.float32)).astype(np.int32)
        contour_orig = contour_orig.reshape(-1, 2)
        if len(contour_orig) == 0:
            return None
        contour_orig[:, 0] = np.clip(contour_orig[:, 0], 0, original_w - 1)
        contour_orig[:, 1] = np.clip(contour_orig[:, 1], 0, original_h - 1)
        return contour_orig

    def _mask_from_detinfo(self, det_info, original_w, original_h):
        """从 mask_infos 的一项 (mc, corp, protos, bbox) 还原与原图同尺寸的 bool mask"""
        mc, corp, protos, bbox = det_info
        x1_c = max(0, min(int(corp[0]), 160))
        y1_c = max(0, min(int(corp[1]), 160))
        x2_c = max(0, min(int(corp[2]), 160))
        y2_c = max(0, min(int(corp[3]), 160))
        region_h, region_w = y2_c - y1_c, x2_c - x1_c
        if region_h <= 0 or region_w <= 0:
            return None
        corp_region = protos[y1_c:y2_c, x1_c:x2_c, :].reshape(-1, 32)
        mask_flat = (corp_region @ mc) > 0.0
        mask_small = mask_flat.reshape(region_h, region_w)

        mask_160 = np.zeros((160, 160), dtype=np.uint8)
        mask_160[y1_c:y2_c, x1_c:x2_c] = (mask_small.astype(np.uint8) * 255)
        mask_full = cv2.resize(mask_160, (original_w, original_h),
                               interpolation=cv2.INTER_NEAREST)
        return mask_full > 127

    def extract_feature_from_bbox(self, image: np.ndarray, bbox: List[float],
                                  det_info=None, pad_color=None, mask_infos=None) -> np.ndarray:
        x1, y1, x2, y2 = map(int, bbox)
        h, w = image.shape[:2]
        x1 = max(0, min(x1, w - 1))
        y1 = max(0, min(y1, h - 1))
        x2 = max(0, min(x2, w - 1))
        y2 = max(0, min(y2, h - 1))
        if x2 <= x1 or y2 <= y1:
            return np.zeros(512, dtype=np.float32)

        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            return np.zeros(512, dtype=np.float32)

        crop_mask = None
        if self.reid_preprocess_mode in ('dataset', 'adaptive'):
            info = det_info
            if info is None and mask_infos is not None:
                det_idx = self._match_det_idx((x1, y1, x2, y2), mask_infos)
                if det_idx != -1:
                    info = mask_infos[det_idx]
            if info is not None:
                full_mask = self._mask_from_detinfo(info, w, h)
                if full_mask is not None:
                    crop_mask = full_mask[y1:y2, x1:x2]

        try:
            if self.reid_encoder is not None:
                return self.reid_encoder.extract_feature(
                    crop, mask_bool=crop_mask, pad_color=pad_color
                )
            return np.zeros(512, dtype=np.float32)
        except Exception as e:
            self.get_logger().warn(f"Feature extraction failed: {e}")
            return np.zeros(512, dtype=np.float32)

    def _compute_similarities(self, features: list, candidate: np.ndarray) -> np.ndarray:
        """矩阵化计算候选与多个历史特征的余弦相似度"""
        if not features:
            return np.array([], dtype=np.float32)
        stacked = np.stack(features, axis=0).astype(np.float32)
        cn = np.linalg.norm(candidate)
        if cn < 1e-8:
            return np.zeros(len(features), dtype=np.float32)
        norms = np.linalg.norm(stacked, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-8)
        sims = (stacked / norms) @ (candidate / cn)
        return sims.astype(np.float32)

    def save_tracked_target(self, track_id: int, bbox: List[float], image: np.ndarray,
                            timestamp: float, mask_infos=None):
        det_info = None
        if mask_infos is not None:
            det_idx = self._match_det_idx(tuple(map(int, bbox)), mask_infos)
            if det_idx != -1:
                det_info = mask_infos[det_idx]

        # 使用检测框判断是否出画，同时检查实际用于提特征的跟踪裁剪框。
        # 有检测列表但未匹配到检测时，本帧不写入特征。
        detection_bbox = det_info[3] if det_info is not None else (bbox if mask_infos is None else ())

        if track_id not in self.tracked_targets:
            pad_color = (128, 128, 128)
            if self.reid_preprocess_mode == 'adaptive':
                x1, y1, x2, y2 = map(int, bbox)
                x1 = max(0, min(x1, image.shape[1] - 1))
                y1 = max(0, min(y1, image.shape[0] - 1))
                x2 = max(0, min(x2, image.shape[1] - 1))
                y2 = max(0, min(y2, image.shape[0] - 1))
                crop = image[y1:y2, x1:x2]
                crop_mask = None
                if det_info is not None and crop.size > 0:
                    full_mask = self._mask_from_detinfo(det_info, image.shape[1], image.shape[0])
                    if full_mask is not None:
                        crop_mask = full_mask[y1:y2, x1:x2]
                if self.reid_encoder is not None:
                    pad_color = self.reid_encoder.compute_adaptive_pad_color(crop, crop_mask)
                self.get_logger().info(
                    f"目标 {track_id} 锁定自适应底色: {pad_color}"
                )

            feature = self.extract_feature_from_bbox(
                image, bbox, det_info=det_info, pad_color=pad_color
            )
            height_pixels = bbox[3] - bbox[1]
            self.tracked_targets[track_id] = TrackedTarget(
                track_id, bbox, feature, height_pixels, timestamp,
                feature_history_size=self.feature_history_size,
                feature_save_interval=self.feature_save_interval,
                pad_color=pad_color, frame_shape=image.shape[:2],
                detection_bbox=detection_bbox)
            return

        target = self.tracked_targets[track_id]

        if target.update_paused:
            target.bbox = bbox
            target.height_pixels = bbox[3] - bbox[1]
            target.last_seen_time = timestamp
            target.lost_frames = 0
            return

        feature = self.extract_feature_from_bbox(
            image, bbox, det_info=det_info, pad_color=target.pad_color
        )
        height_pixels = bbox[3] - bbox[1]
        target.update(bbox, feature, height_pixels, timestamp,
                      frame_shape=image.shape[:2], detection_bbox=detection_bbox)

    def try_recover_lost_target(self, current_tracks: List[Dict], image: np.ndarray,
                                timestamp: float, mask_infos=None) -> Optional[int]:
        """立即尝试找回丢失的跟踪目标

        - lost_frame_count <= 阈值：高度过滤 + 最近可信特征单值匹配
        - lost_frame_count >  阈值：软高度约束 + max + top3均值 双门限
        """
        if self.current_tracking_id is None or self.current_tracking_id not in self.tracked_targets:
            return None

        target = self.tracked_targets[self.current_tracking_id]

        if self.target_lost_time is None:
            self.target_lost_time = timestamp
            self.get_logger().info(f"目标 {self.current_tracking_id} 丢失，开始立即ReID匹配找回")

        skip_height_filter = self.lost_frame_count > self.lost_frame_skip_height_threshold

        if skip_height_filter:
            use_dual = True
            recent = target.get_recent_features(self.reid_recent_feature_k)
            recent = target._filter_outliers(recent, self.reid_outlier_median_thresh)
            match_features = recent if recent else [target.feature]
            self.get_logger().info(
                f"目标 {self.current_tracking_id} 已丢失 {self.lost_frame_count} 帧 "
                f"(>{self.lost_frame_skip_height_threshold})，使用 {len(match_features)} 个历史特征，"
                f"判定: max≥{self.reid_max_similarity_threshold} 且 top3avg≥{self.reid_top3_avg_threshold}"
            )
        else:
            use_dual = False
            match_features = [target.feature]
            self.get_logger().info(
                f"目标 {self.current_tracking_id} 丢失 {self.lost_frame_count} 帧 "
                f"(<={self.lost_frame_skip_height_threshold})，使用最近可信特征单值匹配 "
                f"(阈值={self.reid_similarity_threshold})"
            )

        if not match_features or all(f is None or not np.any(f) for f in match_features):
            self.get_logger().warning(f"目标 {self.current_tracking_id} 无可用特征，跳过找回")
            return None

        candidate_tracks = []
        for track in current_tracks:
            tid = track['track_id']
            is_currently_tracked = (
                tid in self.tracked_persons and
                self.tracked_persons[tid]['is_tracking'] and
                tid != self.current_tracking_id
            )
            if not is_currently_tracked:
                candidate_tracks.append(track)

        if not candidate_tracks:
            return None

        target_height_pixels = target.reid_height_pixels
        if target_height_pixels is None or target_height_pixels <= 0:
            return None
        self.get_logger().info(
            f"目标 {self.current_tracking_id} ReID 参考高度 {target_height_pixels:.1f}px，"
            f"最近跟踪框高度 {target.height_pixels:.1f}px")

        best_match_id = None
        best_score = -1.0
        best_info = None

        for track in candidate_tracks:
            track_id = track['track_id']
            bbox = track['bbox']
            x1, y1, x2, y2 = bbox
            candidate_height_pixels = y2 - y1
            height_ratio = candidate_height_pixels / target_height_pixels
            height_change = abs(1.0 - height_ratio)

            if use_dual:
                if height_change > self.reid_soft_height_threshold:
                    self.get_logger().warning(
                        f"候选 ID:{track_id} 高度变化 {height_change:.3f} > 软阈值 "
                        f"{self.reid_soft_height_threshold}, 拒绝")
                    continue
            else:
                if height_change > self.height_change_threshold:
                    self.get_logger().warning(
                        f"候选 ID:{track_id} 高度变化 {height_change:.3f} > 阈值 "
                        f"{self.height_change_threshold}, 跳过")
                    continue

            cand_det_info = None
            if mask_infos is not None:
                det_idx = self._match_det_idx(tuple(map(int, bbox)), mask_infos)
                if det_idx != -1:
                    cand_det_info = mask_infos[det_idx]

            # ★ 用被找回目标的锁定底色统一处理候选 crop
            candidate_feature = self.extract_feature_from_bbox(
                image, bbox, det_info=cand_det_info, pad_color=target.pad_color
            )
            if candidate_feature is None or not np.any(candidate_feature):
                continue

            sims = self._compute_similarities(match_features, candidate_feature)
            if sims.size == 0:
                continue

            if use_dual:
                sims_list = [float(s) for s in sims]
                sims_str = ", ".join(
                    [f"feat#{i}={s:.4f}" for i, s in enumerate(sims_list)]
                )
                self.get_logger().info(
                    f"  [候选 ID:{track_id}] 历史特征数={len(sims_list)} "
                    f"相似度: [{sims_str}]"
                )

            s_max = float(sims.max())
            s_top3 = target.top3_mean_similarity(sims)

            if use_dual:
                ok = (s_max >= self.reid_max_similarity_threshold and
                      s_top3 >= self.reid_top3_avg_threshold)
                self.get_logger().info(
                    f"候选 ID:{track_id} max={s_max:.4f} top3avg={s_top3:.4f} "
                    f"阈值(max={self.reid_max_similarity_threshold}, "
                    f"top3={self.reid_top3_avg_threshold}) "
                    f"高度变化={height_change:.3f} {'✓' if ok else '✗'}"
                )
                score = 0.6 * s_max + 0.4 * s_top3
            else:
                ok = s_max >= self.reid_similarity_threshold
                self.get_logger().info(
                    f"候选 ID:{track_id} sim={s_max:.4f} 高度变化={height_change:.3f} "
                    f"{'✓' if ok else '✗'}"
                )
                score = s_max

            if ok and score > best_score:
                best_score = score
                best_match_id = track_id
                best_info = (s_max, s_top3, height_change)

        if best_match_id is not None:
            s_max, s_top3, hc = best_info
            self.get_logger().info(
                f"目标 {self.current_tracking_id} ReID找回成功! 匹配ID:{best_match_id} "
                f"max={s_max:.4f} top3avg={s_top3:.4f} 丢失帧数={self.lost_frame_count} "
                f"高度变化={hc:.3f} 使用特征={'历史双门限' if use_dual else '最近可信帧'}"
            )

            target_bbox = next(t['bbox'] for t in candidate_tracks if t['track_id'] == best_match_id)
            target.mark_recovered(timestamp)
            target.update_paused = False
            target.recovery_time = None

            if best_match_id != self.current_tracking_id:
                if best_match_id in self.tracked_targets:
                    new_target = self.tracked_targets[best_match_id]
                    merged_history = list(target.feature_history)
                    for f in new_target.feature_history:
                        if not any(np.allclose(f, old_f, atol=1e-6) for old_f in merged_history):
                            merged_history.append(f)
                    merged_history = merged_history[-self.feature_history_size:]
                    new_target.feature_history.clear()
                    for f in merged_history:
                        new_target.feature_history.append(f)
                    new_target.last_feature_save_time = timestamp
                    # 切换到已有 ID 时沿用原目标的可信高度，直到新框通过质量筛选。
                    new_target.reid_height_pixels = target_height_pixels

                    new_target.switch_to_new_id(best_match_id)
                    new_target.original_track_id = self.current_tracking_id
                    new_target.mark_recovered(timestamp)
                    new_target.update_paused = False
                    new_target.recovery_time = None
                    self.get_logger().info(
                        f"已迁移 {len(merged_history)} 个历史特征到新 ID {best_match_id}"
                    )
                else:
                    target.switch_to_new_id(best_match_id)
                    target.original_track_id = self.current_tracking_id
                    self.tracked_targets[best_match_id] = target

            self.save_tracked_target(best_match_id, target_bbox, image, timestamp,
                                     mask_infos=mask_infos)

            self.target_lost_time = None
            self.lost_frame_count = 0

            if best_match_id in self.tracked_persons:
                self.tracked_persons[best_match_id]['is_tracking'] = True
                self.tracked_persons[best_match_id]['tracking_start_time'] = timestamp
                self.tracked_persons[best_match_id]['last_seen_time'] = timestamp

            return best_match_id

        if use_dual:
            self.get_logger().warning(
                f"目标 {self.current_tracking_id} ReID找回失败: 无候选通过 max+top3avg 双门限"
            )
        else:
            self.get_logger().warning(
                f"目标 {self.current_tracking_id} ReID找回失败: 无候选通过单值匹配 "
                f"(阈值={self.reid_similarity_threshold})"
            )
            
        return None

    def _verify_target_with_reid(self, target: TrackedTarget, track: Dict,
                                 image: np.ndarray, timestamp: float,
                                 mask_infos=None) -> Optional[int]:
        """目标重新出现时的 ReID 验证，与找回逻辑保持同一数学口径"""
        track_id = track['track_id']
        bbox = track['bbox']
        x1, y1, x2, y2 = bbox
        candidate_height_pixels = y2 - y1
        target_height_pixels = target.reid_height_pixels
        if target_height_pixels is None or target_height_pixels <= 0:
            return None
        height_ratio = candidate_height_pixels / target_height_pixels
        height_change = abs(1.0 - height_ratio)

        skip_height_filter = self.lost_frame_count > self.lost_frame_skip_height_threshold

        if not skip_height_filter:
            if height_change > self.height_change_threshold:
                self.get_logger().warning(
                    f"验证 ID:{track_id} 高度变化 {height_change:.3f} > {self.height_change_threshold}, 失败")
                return None
            match_features = [target.feature]
            use_dual = False
        else:
            if height_change > self.reid_soft_height_threshold:
                self.get_logger().warning(
                    f"验证 ID:{track_id} 高度变化 {height_change:.3f} > 软阈值 "
                    f"{self.reid_soft_height_threshold}, 失败")
                return None
            recent = target.get_recent_features(self.reid_recent_feature_k)
            recent = target._filter_outliers(recent, self.reid_outlier_median_thresh)
            match_features = recent if recent else [target.feature]
            use_dual = True

        if not match_features or all(f is None or not np.any(f) for f in match_features):
            return None

        det_info = None
        if mask_infos is not None:
            det_idx = self._match_det_idx(tuple(map(int, bbox)), mask_infos)
            if det_idx != -1:
                det_info = mask_infos[det_idx]

        candidate_feature = self.extract_feature_from_bbox(
            image, bbox, det_info=det_info, pad_color=target.pad_color
        )
        if candidate_feature is None or not np.any(candidate_feature):
            return None

        sims = self._compute_similarities(match_features, candidate_feature)
        if sims.size == 0:
            return None

        s_max = float(sims.max())
        s_top3 = target.top3_mean_similarity(sims)

        if use_dual:
            ok = (s_max >= self.reid_max_similarity_threshold and
                  s_top3 >= self.reid_top3_avg_threshold)
            self.get_logger().info(
                f"验证 ID:{track_id} max={s_max:.4f} top3avg={s_top3:.4f} "
                f"高度变化={height_change:.3f} {'✓' if ok else '✗'}")
        else:
            ok = s_max >= self.reid_similarity_threshold
            self.get_logger().info(
                f"验证 ID:{track_id} sim={s_max:.4f} 高度变化={height_change:.3f} "
                f"{'✓' if ok else '✗'}")

        if not ok:
            return None

        target.mark_recovered(timestamp)
        target.update_paused = False
        target.recovery_time = None
        self.save_tracked_target(target.track_id, bbox, image, timestamp,
                                 mask_infos=mask_infos)
        self.target_lost_time = None
        self.lost_frame_count = 0

        if track_id in self.tracked_persons:
            self.tracked_persons[track_id]['is_tracking'] = True
            self.tracked_persons[track_id]['last_seen_time'] = timestamp
            if track_id != target.track_id:
                self.tracked_persons[track_id]['tracking_start_time'] = timestamp

        self.get_logger().info(f"ReID验证成功: ID {track_id}")
        return track_id

    def parse_nv12_message(self, msg):
        width = msg.width
        total_bytes = len(msg.data)
        if total_bytes % (width * 3 // 2) == 0:
            height = total_bytes // (width * 3 // 2)
        else:
            height = msg.height
            expected = width * height * 3 // 2
            if total_bytes != expected:
                rows = total_bytes // width
                nv12_array = np.frombuffer(msg.data, dtype=np.uint8).reshape((rows, width))
                target_rows = height * 3 // 2
                if rows > target_rows:
                    nv12_array = nv12_array[:target_rows, :]
                return nv12_array, width, height
        nv12_array = np.frombuffer(msg.data, dtype=np.uint8).reshape((height * 3 // 2, width))
        return nv12_array, width, height

    def nv12_to_bgr(self, nv12_array: np.ndarray, width: int, height: int) -> np.ndarray:
        expected_rows = height * 3 // 2
        if nv12_array.shape[0] != expected_rows:
            nv12_array = nv12_array[:expected_rows, :]
        return cv2.cvtColor(nv12_array, cv2.COLOR_YUV2BGR_NV12)

    def image_callback(self, msg):
        current_time = time.time()
        if self.min_process_interval > 0 and current_time - self.last_process_time < self.min_process_interval:
            return

        self.last_process_time = current_time

        try:
            if self.input_encoding and msg.encoding.lower() != self.input_encoding.lower():
                self.get_logger().warn(
                    f"消息 encoding={msg.encoding} 与参数 input_encoding={self.input_encoding} 不一致，"
                    f"将按消息实际 encoding 处理")

            if msg.encoding.lower() != 'nv12':
                cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
                original_h, original_w = cv_image.shape[:2]
                nv12_input = self.model.bgr2nv12(cv_image)
                outputs = self.model.c2numpy(self.model.forward(nv12_input))
                bgr_for_tracker = cv_image
            else:
                nv12_array, original_w, original_h = self.parse_nv12_message(msg)
                outputs = self.model.c2numpy(self.model.forward_nv12(nv12_array))
                bgr_for_tracker = self.nv12_to_bgr(nv12_array, original_w, original_h)

            ids, scores, bboxes, corpes, mces, protos = self.model.postProcess(outputs)

            self.center_half_width = original_w * self.center_rect_width_ratio / 2.0
            center_x = original_w / 2.0
            center_y = original_h / 2.0

            detections = []
            mask_infos = []
            for i, (class_id, score, bbox, corp, mc) in enumerate(zip(ids, scores, bboxes, corpes, mces)):
                if score < self.conf_threshold:
                    continue
                if class_id != self.person_class_id:
                    continue
                x1, y1, x2, y2 = bbox
                w, h = x2 - x1, y2 - y1
                detections.append([x1, y1, w, h, float(score), int(class_id)])
                mask_infos.append((mc, corp, protos, (x1, y1, x2, y2)))

            tracking_results = self.tracker.update(detections, bgr_for_tracker)

            current_track_ids = set()
            track_id_to_bbox = {}
            track_id_to_detidx = {}

            for track in tracking_results:
                x, y, w, h, track_id, score, cls = track[:7]
                track_id = int(track_id)
                x1, y1, x2, y2 = int(x), int(y), int(x + w), int(y + h)
                current_track_ids.add(track_id)
                track_id_to_bbox[track_id] = (x1, y1, x2, y2)

                det_idx = self._match_det_idx((x1, y1, x2, y2), mask_infos)
                track_id_to_detidx[track_id] = det_idx

                if track_id not in self.tracked_persons:
                    self.tracked_persons[track_id] = {
                        'is_tracking': False,
                        'tracking_start_time': 0.0,
                        'last_seen_time': current_time,
                        'first_seen_time': current_time
                    }
                else:
                    self.tracked_persons[track_id]['last_seen_time'] = current_time

            self._frame_contours.clear()

            if not self.lock_fixed:
                for track_id, bbox in track_id_to_bbox.items():
                    cx_obj = (bbox[0] + bbox[2]) / 2.0
                    if abs(cx_obj - center_x) <= self.center_half_width:
                        if track_id not in self.center_candidates:
                            self.center_candidates[track_id] = current_time
                        else:
                            duration = current_time - self.center_candidates[track_id]
                            if duration >= self.center_confirm_time:
                                self.current_tracking_id = track_id
                                self.last_lock_time = current_time
                                self.lock_fixed = True
                                if track_id in self.tracked_persons:
                                    self.tracked_persons[track_id]['is_tracking'] = True
                                    self.tracked_persons[track_id]['tracking_start_time'] = current_time
                                    self.save_tracked_target(
                                        track_id, list(bbox), bgr_for_tracker, current_time,
                                        mask_infos=mask_infos
                                    )
                                    self.get_logger().info(
                                        f"🎯 中心区域锁定目标 ID {track_id} (持续 {duration:.1f}s)"
                                    )
                                    self.center_candidates.clear()
                                    break
                    else:
                        if track_id in self.center_candidates:
                            del self.center_candidates[track_id]

            contour_published = False
            if self.current_tracking_id is not None:
                if self.current_tracking_id not in current_track_ids:
                    # ---------- 目标当前帧未出现：丢失分支 ----------
                    self.lost_frame_count += 1

                    if self.current_tracking_id in self.tracked_targets:
                        self.tracked_targets[self.current_tracking_id].mark_lost()
                    if self.current_tracking_id in self.tracked_persons:
                        self.tracked_persons[self.current_tracking_id]['is_tracking'] = False

                    if self.target_lost_time is None:
                        self.target_lost_time = current_time
                        self.get_logger().warning(
                            f"目标 {self.current_tracking_id} 丢失，启动ReID找回 "
                            f"(丢失帧数: {self.lost_frame_count})"
                        )
                    else:
                        self.get_logger().info(
                            f"目标 {self.current_tracking_id} 持续丢失中, "
                            f"已丢失 {self.lost_frame_count} 帧"
                        )

                    if current_time - self.target_lost_time > self.lost_timeout_threshold:
                        self.get_logger().warning(
                            f"目标 {self.current_tracking_id} 丢失超过 {self.lost_timeout_threshold}s，释放锁定")
                        self._clear_tracking_target()
                    else:
                        current_tracks_dict = [{'track_id': tid, 'bbox': bbox}
                                               for tid, bbox in track_id_to_bbox.items()]
                        recovered_id = self.try_recover_lost_target(
                            current_tracks_dict, bgr_for_tracker, current_time,
                            mask_infos=mask_infos
                        )
                        if recovered_id is not None:
                            old_id = self.current_tracking_id
                            self.current_tracking_id = recovered_id
                            self.target_lost_time = None
                            self.lock_fixed = True
                            self.lost_frame_count = 0          # 找回成功才清零
                            if recovered_id in self.tracked_persons:
                                self.tracked_persons[recovered_id]['is_tracking'] = True
                                self.tracked_persons[recovered_id]['tracking_start_time'] = current_time
                                self.tracked_persons[recovered_id]['last_seen_time'] = current_time
                            if recovered_id in track_id_to_bbox:
                                self.save_tracked_target(
                                    recovered_id, list(track_id_to_bbox[recovered_id]),
                                    bgr_for_tracker, current_time,
                                    mask_infos=mask_infos
                                )
                            self.get_logger().info(
                                f"ReID找回成功，从ID {old_id} 切换到新ID: {recovered_id}")
                else:
                    # ---------- 目标当前帧出现（丢失后重新出现）：验证分支 ----------
                    if self.target_lost_time is not None:
                        track = {
                            'track_id': self.current_tracking_id,
                            'bbox': list(track_id_to_bbox[self.current_tracking_id])
                        }
                        if self.current_tracking_id in self.tracked_targets:
                            verified_id = self._verify_target_with_reid(
                                self.tracked_targets[self.current_tracking_id],
                                track, bgr_for_tracker, current_time,
                                mask_infos=mask_infos
                            )
                            if verified_id is not None:
                                self.target_lost_time = None
                                if self.current_tracking_id in self.tracked_targets:
                                    self.tracked_targets[self.current_tracking_id].lost_frames = 0
                                self.lost_frame_count = 0      # ★ 验证成功才清零
                                self.get_logger().info(
                                    f"目标 {self.current_tracking_id} 重新出现，ReID验证成功，继续跟踪")
                            else:
                                if self.current_tracking_id in self.tracked_targets:
                                    self.tracked_targets[self.current_tracking_id].mark_lost()
                                self.lost_frame_count += 1     # ★ 验证失败继续累加，不退化到单值通道
                                if current_time - self.target_lost_time > self.lost_timeout_threshold:
                                    self.get_logger().warning(
                                        f"目标 {self.current_tracking_id} ReID验证失败超时，释放锁定")
                                    self._clear_tracking_target()
                        else:
                            self.target_lost_time = None
                            self.lost_frame_count = 0

                    if self.current_tracking_id is not None:
                        bbox = track_id_to_bbox[self.current_tracking_id]
                        self.save_tracked_target(
                            self.current_tracking_id, list(bbox), bgr_for_tracker, current_time,
                            mask_infos=mask_infos
                        )
                        # ★ 删除了原来的 self.lost_frame_count = 0（无条件清零）
                        det_idx = track_id_to_detidx.get(self.current_tracking_id, -1)
                        if det_idx != -1 and det_idx < len(mask_infos):
                            mc, corp, protos, _ = mask_infos[det_idx]
                            contour = self.extract_contour(mc, corp, protos, original_h, original_w)
                            if contour is not None and len(contour) > 0:
                                self._frame_contours[det_idx] = contour
                                if rclpy.ok():
                                    self.publish_contour(contour, self.current_tracking_id, msg.header)
                                    contour_published = True

            if rclpy.ok() and not contour_published:
                empty_msg = PolygonStamped()
                empty_msg.header = msg.header
                empty_msg.header.frame_id = "track_none"
                self.contour_pub.publish(empty_msg)

            self._cleanup_old_tracks(current_time, current_track_ids)

            self._publish_results(
                bgr_for_tracker, tracking_results, mask_infos, msg.header,
                center_x, center_y, original_w, original_h)

        except Exception as e:
            self.get_logger().error(f"Image processing error: {str(e)}")

    def _match_det_idx(self, track_bbox, mask_infos, iou_thresh=0.3):
        if not mask_infos:
            return -1
        tx1, ty1, tx2, ty2 = track_bbox
        best_idx = -1
        best_iou = iou_thresh
        for idx, (mc, corp, protos, bbox) in enumerate(mask_infos):
            dx1, dy1, dx2, dy2 = bbox
            ix1 = max(tx1, dx1); iy1 = max(ty1, dy1)
            ix2 = min(tx2, dx2); iy2 = min(ty2, dy2)
            iw = max(0, ix2 - ix1); ih = max(0, iy2 - iy1)
            inter = iw * ih
            if inter <= 0:
                continue
            area_t = max(1, (tx2 - tx1) * (ty2 - ty1))
            area_d = max(1, (dx2 - dx1) * (dy2 - dy1))
            iou = inter / float(area_t + area_d - inter + 1e-8)
            if iou > best_iou:
                best_iou = iou
                best_idx = idx
        return best_idx

    def _publish_results(self, image, tracks, mask_infos, header,
                         center_x, center_y, image_w, image_h):
        if self.enable_visualization and self.detect_pose_pub is not None:
            display_image = self.draw_visualization(
                image, tracks, mask_infos, center_x, center_y,
                self.center_half_width, image_w, image_h)

            if self.visual_publish_width > 0 and display_image.shape[1] > self.visual_publish_width:
                h, w = display_image.shape[:2]
                scale = float(self.visual_publish_width) / float(w)
                new_size = (self.visual_publish_width, int(h * scale))
                display_image = cv2.resize(display_image, new_size, interpolation=cv2.INTER_AREA)

            if self.visual_encoding.lower() == 'rgb8':
                display_out = cv2.cvtColor(display_image, cv2.COLOR_BGR2RGB)
                combined_msg = self.bridge.cv2_to_imgmsg(display_out, encoding='rgb8')
            else:
                combined_msg = self.bridge.cv2_to_imgmsg(display_image, encoding='bgr8')

            combined_msg.header = header
            if rclpy.ok():
                self.detect_pose_pub.publish(combined_msg)

        if rclpy.ok():
            self.publish_track_box(tracks, header)

    def publish_contour(self, contour, track_id, header):
        polygon_msg = PolygonStamped()
        polygon_msg.header = header
        polygon_msg.header.frame_id = f"track_{track_id}"
        for pt in contour:
            p = Point32()
            if pt.ndim == 2 and pt.shape[0] == 1:
                p.x = float(pt[0][0])
                p.y = float(pt[0][1])
            else:
                p.x = float(pt[0])
                p.y = float(pt[1])
            p.z = 0.0
            polygon_msg.polygon.points.append(p)
        self.contour_pub.publish(polygon_msg)

    def publish_track_box(self, tracks, header):
        polygon_msg = PolygonStamped()
        polygon_msg.header = header
        polygon_msg.header.frame_id = "camera_link"
        points = []
        if self.current_tracking_id is not None:
            target_track = None
            for track in tracks:
                if int(track[4]) == self.current_tracking_id:
                    target_track = track
                    break
            if target_track is not None:
                x, y, w, h, track_id, score, cls = target_track[:7]
                x1, y1, x2, y2 = int(x), int(y), int(x + w), int(y + h)
                points.append(Point32(x=float(track_id), y=1.0, z=0.0))
                points.append(Point32(x=float(x1), y=float(y1), z=0.0))
                points.append(Point32(x=float(x2), y=float(y2), z=0.0))
            else:
                points.append(Point32(x=float(self.current_tracking_id), y=0.0, z=0.0))
                points.append(Point32(x=0.0, y=0.0, z=0.0))
                points.append(Point32(x=0.0, y=0.0, z=0.0))
        else:
            points = [Point32(x=0.0, y=0.0, z=0.0) for _ in range(3)]
        polygon_msg.polygon.points = points
        self.track_box_pub.publish(polygon_msg)

    def draw_visualization(self, image, tracks, mask_infos, center_x, center_y,
                           center_half_width, image_w, image_h):
        display = image.copy()

        if self.draw_center_zone:
            x1 = int(max(0, center_x - center_half_width))
            x2 = int(min(image_w - 1, center_x + center_half_width))
            y1 = 0
            y2 = int(image_h - 1)

            overlay = display.copy()
            light_yellow = (150, 255, 255)
            cv2.rectangle(overlay, (x1, y1), (x2, y2), light_yellow, -1)
            cv2.addWeighted(overlay, 0.12, display, 0.88, 0, display)

            border_color = (120, 230, 255)
            cv2.rectangle(display, (x1, y1), (x2, y2), border_color, 1)
            cv2.line(display, (int(center_x), y1), (int(center_x), y2), (100, 100, 240), 1)
            cv2.putText(display, "Center Zone", (x1 + 5, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, border_color, 1)

        for det_idx, (mc, corp, protos, bbox) in enumerate(mask_infos):
            contour = self._frame_contours.get(det_idx)
            if contour is not None and len(contour) > 0:
                try:
                    cv2.polylines(display, [contour], True, (0, 255, 0), 1)
                except cv2.error:
                    pass

        for track in tracks:
            x, y, w, h, track_id, score, cls = track[:7]
            track_id = int(track_id)
            x1, y1, x2, y2 = int(x), int(y), int(x + w), int(y + h)

            is_tracking = (track_id == self.current_tracking_id)
            is_candidate = (not self.lock_fixed) and (not is_tracking) and (track_id in self.center_candidates)

            if is_tracking:
                color = (0, 0, 255)
                thickness = 3
                if self.target_lost_time is not None:
                    label = f"TRACKING ID:{track_id} LOST({self.lost_frame_count}f)"
                else:
                    label = f"TRACKING ID:{track_id} {score:.2f}"
            elif is_candidate:
                elapsed = time.time() - self.center_candidates[track_id]
                remaining = max(0, self.center_confirm_time - elapsed)
                color = (0, 255, 255)
                thickness = 2
                label = f"Candidate {elapsed:.1f}s (Remain {remaining:.1f}s)"
            else:
                color = (255, 0, 0)
                thickness = 1
                label = f"ID:{track_id} {score:.2f}"

            cv2.rectangle(display, (x1, y1), (x2, y2), color, thickness)
            cv2.putText(display, label, (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

        return display

    def _clear_tracking_target(self):
        if self.current_tracking_id is not None:
            target_id = self.current_tracking_id
            if target_id in self.tracked_persons:
                del self.tracked_persons[target_id]
            if target_id in self.tracked_targets:
                del self.tracked_targets[target_id]

        self.current_tracking_id = None
        self.target_lost_time = None
        self.lock_fixed = False
        self.last_lock_time = None
        self.center_candidates.clear()
        self.lost_frame_count = 0

    def _cleanup_old_tracks(self, current_time: float, current_track_ids: set):
        max_track_age = self.track_cleanup_age
        if self.lock_fixed:
            for cid in list(self.center_candidates.keys()):
                if cid != self.current_tracking_id:
                    del self.center_candidates[cid]

        for track_id in list(self.tracked_persons.keys()):
            if track_id == self.current_tracking_id:
                continue
            if track_id not in current_track_ids:
                last_seen = self.tracked_persons[track_id]['last_seen_time']
                if current_time - last_seen > max_track_age:
                    self._remove_track(track_id)

    def _remove_track(self, track_id: int):
        if track_id in self.tracked_persons:
            del self.tracked_persons[track_id]
        if track_id in self.tracked_targets:
            target = self.tracked_targets[track_id]
            if target.is_switched and target.original_track_id not in self.tracked_targets:
                original_id = target.original_track_id
                self.tracked_targets[original_id] = copy.deepcopy(target)
                self.tracked_targets[original_id].track_id = original_id
                self.tracked_targets[original_id].is_switched = False
            del self.tracked_targets[track_id]
        if track_id in self.center_candidates:
            del self.center_candidates[track_id]


def main(args=None):
    rclpy.init(args=args)

    try:
        node = YOLOv8SegROSNode()
        executor = MultiThreadedExecutor()
        executor.add_node(node)

        try:
            executor.spin()
        finally:
            executor.shutdown()
            node.destroy_node()

    except Exception as e:
        print(f"Node initialization failed: {e}")
    finally:
        rclpy.shutdown()


if __name__ == '__main__':
    main()