<div align="center">

# ⚔️ ArknightsClash

**明日方舟竞猜对决 AI — 基于深度学习的实时预测与自动化系统**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep_Learning-EE4C2C.svg)](https://pytorch.org/)
[![MaaFramework](https://img.shields.io/badge/MaaFramework-Automation-green.svg)](https://github.com/MaaXYZ/MaaFramework)

![image-20260508015938643](README.assets/image-20260508015938643.png)

</div>

---

> **🏆 整体胜率 ~70% | 🔄 泛化适配新敌人 | 🧠 越打越准的在线学习**
>
> 基于 Embedding 向量空间的对战预测，而非硬编码规则——当活动出现新敌人时模型可**自动泛化识别与预测**，无需手动更新策略。

---

## 📖 项目简介

ArknightsClash 是一个面向**明日方舟竞猜对决**玩法的全自动 AI 系统，实现了从**屏幕感知 → 敌人识别 → 胜负预测 → 自动操作 → 在线学习**的完整闭环。不同于传统的规则脚本，本项目核心采用**深度学习模型**进行实时对战预测，并通过**经验回放机制**在每局对战后持续优化模型，越打越准。

### 🎯 核心能力

| 能力 | 说明 |
|------|------|
| 🔍 敌人种类识别 | 基于 MobileNetV3 + ONNX 的特征向量匹配，150+ 怪物实时识别 |
| 🔢 敌人数量识别 | 基于 ddddocr 的多策略 OCR，含二值化/锐化/纠错等自优化管线 |
| 🧠 胜负预测 | PyTorch Embedding 神经网络，怪物嵌入 + 数量对数平滑 + 经验回放训练 |
| 🔄 持续学习 | 每局对战后自动训练更新模型，对称数据增强防止过拟合 |
| 🤖 全自动操作 | MaaFramework 驱动 ADB 控制，从匹配 → 识别 → 下注 → 判定全自动 |
| 💾 数据持久化 | 对战数据 CSV 归档 + 模型权重 + 经验回放池，支持断点恢复训练 |

### 💎 核心优势

| 优势 | 说明 |
|------|------|
| 🏆 **~70% 整体胜率** | 基于深度学习的对战预测，实际对局胜率稳定在 70% 左右，远超随机猜测的 50% 基线 |
| 🔮 **新敌人泛化能力** | 采用 Embedding 向量空间表示怪物，模型通过语义嵌入自动理解新敌人特征，无需为每次活动重新编写规则 |
| 📈 **在线持续进化** | 经验回放 + 每局训练，模型随着对局积累越打越准，自动适应版本变化 |
| ⚡ **端到端全自动** | 从截图识别到下注操作零人工干预，真正实现"挂机即用" |

---

## 🏗️ 系统架构

```mermaid
graph TB
    subgraph 感知层
        A1[MaaFramework<br/>截屏 + 文字检测]
    end
    subgraph 识别层
        B1[EnemyVectorMatcher<br/>MobileNetV3 ONNX<br/>余弦相似度匹配]
        B2[NumberRecognizer<br/>ddddocr 多策略 OCR<br/>5 级预处理管线]
    end
    subgraph 决策层
        C1[BattleTrainer<br/>PyTorch Embedding<br/>经验回放 + 镜像增强]
    end
    subgraph 执行层
        D1[ADB Controller<br/>雷电模拟器<br/>自动点击 / 场景导航]
    end
    subgraph 数据持久层
        E1[battle_dataset.csv<br/>对战历史数据]
        E2[battle_model.pth<br/>模型权重]
        E3[battle_history.json<br/>经验回放池]
    end

    A1 -->|ROI 截图| B1
    A1 -->|ROI 截图| B2
    B1 -->|怪物种类| C1
    B2 -->|怪物数量| C1
    C1 -->|胜率预测| D1
    D1 -->|对局结果| E1
    C1 -->|模型保存| E2
    C1 -->|回放池| E3
    E1 -->|历史训练| C1
    E2 -->|加载权重| C1
    E3 -->|采样训练| C1

    style 感知层 fill:#e3f2fd,stroke:#1565c0
    style 识别层 fill:#fff3e0,stroke:#ef6c00
    style 决策层 fill:#fce4ec,stroke:#c62828
    style 执行层 fill:#e8f5e9,stroke:#2e7d32
    style 数据持久层 fill:#f3e5f5,stroke:#6a1b9a
```

---

## 🧠 深度学习模型

### BattleNet — 对战预测网络

```mermaid
graph TD
    INPUT["输入: [左方怪物ID × 数量, 右方怪物ID × 数量]"]
    EMB["Monster Embedding<br/>(2000 → 32维)<br/>怪物种类语义嵌入"]
    LOG["数量对数平滑<br/>log1p(count) × Embedding<br/>加权求和 — 边际递减效应"]
    CONCAT["左右队伍向量拼接<br/>(64维)"]
    FC1["FC(64→128)<br/>LayerNorm → LeakyReLU<br/>Dropout(0.3)"]
    FC2["FC(128→64)<br/>LayerNorm → LeakyReLU"]
    FC3["FC(64→1)<br/>Sigmoid"]
    OUT["胜率预测<br/>≥50% → 支持左方<br/><50% → 支持右方"]

    INPUT --> EMB --> LOG --> CONCAT --> FC1 --> FC2 --> FC3 --> OUT

    style INPUT fill:#bbdefb,stroke:#1565c0
    style EMB fill:#c8e6c9,stroke:#2e7d32
    style LOG fill:#fff9c4,stroke:#f9a825
    style CONCAT fill:#ffe0b2,stroke:#ef6c00
    style FC1 fill:#f8bbd0,stroke:#c62828
    style FC2 fill:#f8bbd0,stroke:#c62828
    style FC3 fill:#e1bee7,stroke:#6a1b9a
    style OUT fill:#b2dfdb,stroke:#00695c
```

**关键设计：**
- **对数数量平滑**：`log1p(count)` — 26 个小怪不会产生 26 倍战力，对数处理更符合边际递减效应
- **经验回放训练 (Experience Replay)**：每局新数据加入回放池，随机采样 Batch 训练，避免灾难性遗忘
- **对称数据增强**：自动生成左右镜像对局 (胜败翻转)，数据量翻倍且消除左右位置偏差
- **LayerNorm + Dropout**：防止数值爆炸与过拟合

### EnemyVectorMatcher — 敌人特征匹配器

- **骨干网络**：MobileNetV3 Small (导出为 ONNX，CPU 推理极快)
- **匹配策略**：余弦相似度，阈值 > 0.72 判定为识别成功
- **预处理优化**：
  - 底图：Alpha 通道裁切 → 15% 中心缩减裁切 (去除边缘杂色)
  - 截图：完整保留 (实战场景下不裁切)
  - 统一 ImageNet 标准化 + 224×224 Resize

### NumberRecognizer — 数字 OCR 识别器

- **引擎**：ddddocr (轻量级 OCR，无需 GPU)
- **多策略管线**：依次尝试 5 种预处理策略，优先使用干净策略保护字形
  1. 高阈值二值化 (225) — 保护 3/6/8/9 字形
  2. 中阈值二值化 (210)
  3. 中高阈值 + 锐化 + 微量加粗 — 针对 11/12 等多位数
  4. 极高阈值 (240) — 抗光晕
  5. 低阈值 + 加粗 — 兜底策略
- **智能纠错**：`l→1, O→0, S→5, B→8` 等常见 OCR 错误映射
- **轮廓 + 投影混合裁剪**：先找轮廓定位，断裂时回退到投影法

---

## 📁 项目结构

```
ArknightsClash/
├── demo/                          # 核心代码
│   ├── my_demo1.py                 # 🎯 主程序：采集→识别→预测→操作→学习 全流程
│   ├── 数据恢复训练脚本.py          # 🔄 从 CSV 历史数据恢复训练模型
│   ├── get_enemy_data.py           # 📥 从 PRTS Wiki 批量下载敌人头像
│   ├── model/
│   │   ├── BattleTrainer.py        # 🧠 PyTorch 对战预测网络 + 经验回放训练器
│   │   ├── EnemyVectorMatcher.py   # 🔍 MobileNetV3 ONNX 敌人特征匹配器
│   │   └── NumberRecognizer.py     # 🔢 ddddocr 多策略数字识别器
│   └── config/
│       └── maa_option.json         # MaaFramework 运行配置
├── assets/
│   └── resource/
│       ├── data/
│       │   └── enemies.json        # 📋 敌人属性数据库 (970KB, PRTS Wiki)
│       ├── image/
│       │   └── enemies/            # 🖼️ 敌人头像底库 (150+ PNG)
│       ├── model/
│       │   ├── mobilenetv3_feature.onnx  # 🤖 MobileNetV3 特征提取模型 (3.5MB)
│       │   └── ocr/                # ddddocr 模型文件
│       └── pipeline/
│           └── num_ocr.json        # 数字 OCR ROI 配置
├── agent/                          # MaaFramework Agent 扩展
│   ├── main.py                     # Agent 服务入口
│   ├── my_action.py                # 自定义动作注册
│   └── my_reco.py                  # 自定义识别器注册
├── battle_dataset.csv              # 📊 对战历史数据集 (1200+ 对局)
├── battle_model.pth                # 💾 PyTorch 模型权重
├── battle_history.json             # 📝 经验回放池
├── monster_ids.json                # 🏷️ 怪物名称→ID 映射表
├── config/                         # 全局配置
├── tools/                          # 开发工具集
└── docs/                           # 开发文档
```

---

## 🚀 快速开始

### 环境要求

- Python 3.8+
- Android 模拟器 (推荐雷电模拟器)
- ADB 调试已开启

### 安装依赖

```bash
# 深度学习 & 图像识别
pip install torch torchvision
pip install onnxruntime opencv-python numpy

# OCR 识别
pip install ddddocr

# MaaFramework Python 绑定
pip install maafw

# 数据处理
pip install requests matplotlib
```

### 运行

```bash
# 1. 下载敌人头像数据 (首次运行)
python demo/get_enemy_data.py

# 2. (可选) 从历史数据恢复训练模型
python demo/数据恢复训练脚本.py

# 3. 启动主程序 — 连接模拟器后全自动运行（模拟器需要进入到活动主页）
python demo/my_demo1.py
```

### 恢复训练

如果你已有 `battle_dataset.csv` 历史数据，可以预训练模型：

```bash
python demo/数据恢复训练脚本.py  # 默认 5 个 Epoch
```

该脚本会：
1. 读取 CSV 中的所有历史对局
2. 划分训练集/验证集 (85%/15%)
3. 使用经验回放 + 镜像增强训练模型
4. 输出每个 Epoch 的 Loss 和泛化胜率
5. 保存模型权重和回放池

---

## 🔬 技术细节

### 数据流

```mermaid
graph TB
    A["📸 截屏"] --> B["✂️ ROI 裁切 (6个位置)"]
    B --> C["🔍 EnemyVectorMatcher<br/>怪物种类识别"]
    B --> D["🔢 NumberRecognizer<br/>怪物数量识别"]
    C --> E["⚔️ 队伍组合<br/>左方 ×3 / 右方 ×3"]
    D --> E
    E --> F["🧠 BattleNet<br/>predict_win_rate()"]
    F --> G{"胜率 ≥ 50%?"}
    G -->|是| H["⬅️ 支持左方"]
    G -->|否| I["➡️ 支持右方"]
    H --> J["📊 对战结束 → 结果判定"]
    I --> J
    J --> K["💾 保存 CSV + 经验回放训练 + 更新模型"]

    style A fill:#bbdefb,stroke:#1565c0
    style C fill:#fff3e0,stroke:#ef6c00
    style D fill:#fff3e0,stroke:#ef6c00
    style F fill:#f8bbd0,stroke:#c62828
    style G fill:#ffe0b2,stroke:#ef6c00
    style J fill:#c8e6c9,stroke:#2e7d32
    style K fill:#e1bee7,stroke:#6a1b9a
```

### 识别精度优化

| 技术 | 应用场景 | 效果 |
|------|---------|------|
| Alpha 通道裁切 | 底图预处理 | 去除 PNG 透明边距，聚焦核心特征 |
| 15% 中心裁切 | 底图预处理 | 过滤边缘杂色，提升匹配准确率 |
| 对数数量平滑 | 模型输入 | 防止大数量主导梯度，拟合边际递减 |
| 对称数据增强 | 训练策略 | 消除左右位置偏差，数据量翻倍 |
| 多策略 OCR 管线 | 数字识别 | 5 种预处理策略级联，覆盖各种光照条件 |

---

## 📊 数据集

`battle_dataset.csv` 包含 1200+ 条真实对战记录，字段格式：

| 字段 | 说明 |
|------|------|
| `L1_Name` / `L1_Num` | 左方第 1 个怪物的名称 / 数量 |
| `L2_Name` / `L2_Num` | 左方第 2 个怪物 (可空) |
| `L3_Name` / `L3_Num` | 左方第 3 个怪物 (可空) |
| `R1_Name` / `R1_Num` | 右方第 1 个怪物的名称 / 数量 |
| `R2_Name` / `R2_Num` | 右方第 2 个怪物 (可空) |
| `R3_Name` / `R3_Num` | 右方第 3 个怪物 (可空) |
| `Winner` | 0 = 左方胜利, 1 = 右方胜利 |

### 数据分布

```mermaid
pie title 对战结果分布
    "左方胜利 (Winner=0)" : 50
    "右方胜利 (Winner=1)" : 50
```

```mermaid
graph TB
    A["📊 battle_dataset.csv<br/>1200+ 对局"]
    B["📝 battle_history.json<br/>经验回放池"]
    C["✨ 镜像增强后<br/>2400+ 训练样本"]
    A -->|镜像翻转| C
    B -->|随机采样| C

    style A fill:#bbdefb,stroke:#1565c0
    style B fill:#fff9c4,stroke:#f9a825
    style C fill:#c8e6c9,stroke:#2e7d32
```

---

## 🛠️ 技术栈

| 领域 | 技术 |
|------|------|
| 深度学习框架 | PyTorch |
| 图像特征提取 | ONNX Runtime + MobileNetV3 |
| OCR 识别 | ddddocr + OpenCV |
| 自动化框架 | MaaFramework |
| 设备控制 | ADB (Android Debug Bridge) |
| 数据采集 | PRTS Wiki API |
| 编程语言 | Python |

---

## ⚠️ 注意事项

- 本项目仅用于学习和研究目的，请遵守游戏服务条款
- 默认连接雷电模拟器，如使用其他模拟器需修改 `device_name` 参数
- 敌人头像需通过 `get_enemy_data.py` 从 PRTS Wiki 下载
- 模型在数据量较少时可能表现不佳，建议先积累 500+ 对局数据

---

## 📜 开源协议

本项目基于 [MIT License](LICENSE) 开源。

---

## 🙏 鸣谢

- **[MaaFramework](https://github.com/MaaXYZ/MaaFramework)** — 强大的自动化黑盒测试框架
- **[MaaAssistantArknights](https://github.com/MaaAssistantArknights/MaaAssistantArknights)** — MAA 生态
- **[PRTS Wiki](https://prts.wiki/)** — 明日方舟敌人数据与头像来源
- **[PyTorch](https://pytorch.org/)** — 深度学习框架
- **[MobileNetV3](https://arxiv.org/abs/1905.02244)** — 轻量级特征提取骨干网络
