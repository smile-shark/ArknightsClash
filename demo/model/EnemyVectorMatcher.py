import numpy as np
import cv2
import os
import onnxruntime as ort
from matplotlib import pyplot as plt


class EnemyVectorMatcher:
    def __init__(self, model_path='mobilenetv3_feature.onnx', target_dir='target/monsters'):
        """
        初始化怪物识别器
        :param model_path: ONNX 特征提取模型的路径
        :param target_dir: 存放怪物样本图片的目录
        """
        # 加载 ONNX 模型
        self.session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name

        self.feature_library = []
        self._load_library(target_dir)

    def _get_content_bbox(self, img_bgra):
        """
        通过 Alpha 通道计算非透明区域的边界框
        """
        if img_bgra.shape[2] != 4:
            return None

        alpha = img_bgra[:, :, 3]
        coords = cv2.findNonZero(alpha)
        if coords is not None:
            return cv2.boundingRect(coords)
        return None

    def _apply_margin_crop(self, img, margin_ratio=0.15):
        """
        中心裁切，丢弃边缘的 margin_ratio 比例
        :param margin_ratio: 丢弃比例（0.15 表示边缘各丢弃 15%，保留中心 70% 区域）
        """
        h, w = img.shape[:2]
        m_h = int(h * margin_ratio)
        m_w = int(w * margin_ratio)

        # 确保裁切后还有内容
        if h > 2 * m_h and w > 2 * m_w:
            return img[m_h:h - m_h, m_w:w - m_w]
        return img

    def _preprocess(self, img_np, is_library=False):
        """
        图像预处理
        :param is_library: 如果是底图，则应用中心缩减裁切；如果是截图，则保持完整内容
        """
        # 1. 颜色空间转换 (BGR/BGRA -> RGB)
        if img_np.shape[2] == 4:
            img = cv2.cvtColor(img_np, cv2.COLOR_BGRA2RGB)
        else:
            img = cv2.cvtColor(img_np, cv2.COLOR_BGR2RGB)

        # 2. 裁切策略差异化
        if is_library:
            # 底图进行中心裁切，以过滤边缘可能的杂色或残余透明
            img = self._apply_margin_crop(img, margin_ratio=0.15)
        else:

            # 实时匹配的截图不进行裁切，直接使用完整图像
            pass

        # 3. 缩放并归一化 (Resize 到 224x224 是模型要求的固定输入)
        img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_CUBIC)
        img = img.astype(np.float32) / 255.0

        # 4. 标准化 (ImageNet 标准)
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        img = (img - mean) / std

        # 5. 维度转换 HWC -> CHW
        img = img.transpose(2, 0, 1)
        img = np.expand_dims(img, axis=0)
        return img.astype(np.float32)

    def _extract_vector(self, img_np, is_library=False):
        """
        提取特征向量
        """
        input_data = self._preprocess(img_np, is_library=is_library)
        outputs = self.session.run(None, {self.input_name: input_data})
        vector = outputs[0].flatten()

        norm = np.linalg.norm(vector)
        if norm > 1e-6:
            vector = vector / norm
        return vector

    def _load_library(self, target_dir):
        """
        预加载底库：切除透明部分后再提取核心特征
        """
        if not os.path.exists(target_dir):
            print(f"错误: 未找到目标目录 {target_dir}")
            return

        print("正在初始化怪物特征库...")
        valid_extensions = ('.png', '.jpg', '.jpeg', '.bmp')

        for filename in os.listdir(target_dir):
            if filename.lower().endswith(valid_extensions):
                img_path = os.path.join(target_dir, filename)
                try:
                    img_data = np.fromfile(img_path, dtype=np.uint8)
                    img = cv2.imdecode(img_data, cv2.IMREAD_UNCHANGED)

                    if img is not None:
                        # 1. 如果是 PNG，先根据 Alpha 通道切除所有纯透明区域
                        if img.shape[2] == 4:
                            bbox = self._get_content_bbox(img)
                            if bbox:
                                x, y, w, h = bbox
                                img = img[y:y + h, x:x + w]

                        # 2. 提取特征（底图模式：会触发 _preprocess 中的 15% 缩进裁切）
                        vector = self._extract_vector(img, is_library=True)
                        self.feature_library.append({
                            "name": os.path.splitext(filename)[0].split('_')[0],
                            "vector": vector
                        })
                except Exception as e:
                    print(f"处理底库失败 {filename}: {e}")
                    continue
        print(f"特征库初始化完成。")

    def match(self, roi_image):
        """
        匹配逻辑：对传入截图进行完整识别，不再裁切
        :param roi_image: 截图获得的 BGR 图像
        """
        if not self.feature_library:
            return None, 0.0

        # 提取截图向量（截图模式：is_library=False，跳过裁切逻辑）
        target_vector = self._extract_vector(roi_image, is_library=False)

        best_name = None
        max_sim = -1.0

        for item in self.feature_library:
            sim = np.dot(target_vector, item["vector"])
            if sim > max_sim:
                max_sim = sim
                best_name = item["name"]

        return best_name, float(max_sim)
