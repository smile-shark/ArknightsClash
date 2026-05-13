import cv2
import numpy as np

try:
    try:
        import ddddocr
    except ImportError:
        from ddddocr import ddddocr
    HAS_DDDDOCR = True
except ImportError:
    HAS_DDDDOCR = False


class NumberRecognizer:
    def __init__(self, min_confidence=0.7):
        """
        初始化数字识别器
        """
        self.min_confidence = min_confidence
        self.ocr = None

        if HAS_DDDDOCR:
            try:
                self.ocr = ddddocr.DdddOcr(show_ad=False, beta=True)
            except Exception as e:
                print(f"ddddocr 初始化失败: {e}")
                self.ocr = None
        else:
            print("未检测到 ddddocr 库，请执行: pip install ddddocr")

    def _preprocess(self, image, thresh, use_dilate, use_sharpen=False):
        """
        平衡版预处理：保留多位捕获能力，但限制破坏性的加粗
        """
        if image is None: return None

        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        # 1. 锐化（仅在需要时开启，增强对比度）
        if use_sharpen:
            kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
            gray = cv2.filter2D(gray, -1, kernel)

        # 2. 二值化
        _, binary = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)

        # 3. 限制加粗：仅使用 1x1 或非常小的核，防止 3 变成 5
        if use_dilate:
            # 使用更温和的 2x1 核（纵向不加粗，只微调横向）
            kernel_dilate = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 1))
            binary = cv2.dilate(binary, kernel_dilate, iterations=1)

        # 4. 智能区域裁剪：先找轮廓，如果轮廓断裂再用投影补救
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid_boxes = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if 8 <= h <= 60 and w >= 2:
                valid_boxes.append((x, y, w, h))

        if not valid_boxes:
            # 只有轮廓完全失效才用投影保底
            col_counts = np.sum(binary, axis=0) / 255
            active_cols = np.where(col_counts > 3)[0]
            if len(active_cols) == 0: return None
            min_x, max_x = np.min(active_cols), np.max(active_cols)
        else:
            # 合并所有符合条件的轮廓
            min_x = min([b[0] for b in valid_boxes])
            max_x = max([b[0] + b[2] for b in valid_boxes])

        # Y 轴边界计算
        row_counts = np.sum(binary[:, min_x:max_x + 1], axis=1) / 255
        active_rows = np.where(row_counts > 1)[0]
        if len(active_rows) == 0: return None
        min_y, max_y = np.min(active_rows), np.max(active_rows)

        cropped = binary[min_y:max_y + 1, min_x:max_x + 1]
        inverted = cv2.bitwise_not(cropped)

        # 5. 画布优化：不要让边距过大，否则数字会缩得很小导致模糊
        h_c, w_c = inverted.shape
        # 针对 3x3 这种小图，边距给 10 像素足够了
        pad = 15
        side_h = h_c + pad * 2
        side_w = w_c + pad * 2
        canvas = np.full((side_h, side_w), 255, dtype=np.uint8)
        canvas[pad:pad + h_c, pad:pad + w_c] = inverted

        return canvas

    def recognize(self, image):
        """
        多策略识别：优先尝试原始清晰度
        """
        if image is None or image.size == 0: return ""
        if not self.ocr: return "OCR_INIT_FAILED"

        # 策略重排：
        # 1. 优先使用“不加粗”的干净策略，保护 3, 6, 8, 9
        # 2. 只有识别不到时，才启用锐化和加粗
        strategies = [
            (225, False, False),  # 1. 标准高阈值（最保护字形）
            (210, False, False),  # 2. 中阈值
            (215, True, True),  # 3. 中高阈值 + 锐化 + 微量加粗 (针对 11/12)
            (240, False, False),  # 4. 极高阈值 (抗光晕)
            (190, False, True)  # 5. 低阈值 + 锐化
        ]

        for thresh, use_dilate, use_sharpen in strategies:
            processed_img = self._preprocess(image, thresh, use_dilate, use_sharpen)
            if processed_img is None: continue

            _, img_bytes = cv2.imencode('.png', processed_img)
            try:
                raw_res = self.ocr.classification(img_bytes.tobytes())

                # 字符映射
                replacements = {
                    'l': '1', 'I': '1', 'i': '1', '|': '1', 'J': '1',
                    'O': '0', 'o': '0', 'D': '0', 'S': '5', 's': '5',
                    'B': '8', 'g': '9', 'q': '9'
                }
                for k, v in replacements.items():
                    raw_res = raw_res.replace(k, v)

                result = "".join(filter(str.isdigit, raw_res))
                if result:
                    return result
            except Exception:
                continue

        return ""
