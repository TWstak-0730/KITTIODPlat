# ODPlatform 功能说明书

> **版本**: 1.0.0
> **日期**: 2026-07-08
> **状态**: D1-D8 全部完成

---

## 一、项目概述

ODPlatform 是一个通用目标检测开发平台，覆盖从数据接入、格式转换、训练、评估到推理的全流程。采用 Monorepo 架构，包含核心引擎、Web后端、Web前端、桌面端等多个模块。

### 1.1 核心理念

- **算法是可替换的变量，工程链路是稳定的常量**
- **输入与产物、原始与派生必须分家**
- **依赖只能单向流动，不许成环**
- **共享资产上提，私有资产下沉**

### 1.2 技术栈

| 类别 | 技术 |
|------|------|
| Python | 3.10+ |
| 深度学习框架 | PyTorch 2.0+, Ultralytics YOLO |
| 配置管理 | Pydantic v2 |
| 日志系统 | colorlog |
| 测试框架 | pytest |
| 代码质量 | ruff, mypy |

---

## 二、目录结构

```
ODPlatform-Dev/
├── .odp-workspace              # 项目根标记文件
├── pyproject.toml              # 仓库级配置
├── apps/
│   ├── platform/               # 核心引擎
│   │   ├── pyproject.toml      # 包配置
│   │   ├── src/od_platform/    # 源代码
│   │   │   ├── cli/            # 命令行入口
│   │   │   ├── common/         # 公共基础设施
│   │   │   ├── data_pipeline/  # 数据流水线
│   │   │   ├── data_cleaning/  # 数据清洗
│   │   │   ├── evaluation/     # 模型评估
│   │   │   ├── frame_source/   # 帧输入源
│   │   │   ├── inference/      # 推理服务
│   │   │   ├── runtime_config/ # 运行配置
│   │   │   ├── training/       # 模型训练
│   │   │   ├── validate_dataset/ # 数据验证
│   │   │   └── visualization/  # 可视化
│   │   └── tests/              # 测试
│   ├── web-backend/            # Web后端（待实现）
│   ├── web-frontend/           # Web前端（待实现）
│   └── desktop/                # 桌面端（待实现）
├── data/                       # 共享数据
│   ├── raw/                    # 原始数据（只读）
│   └── processed/              # 处理后的数据集
├── models/                     # 共享权重
│   ├── pretrained/             # 预训练权重
│   └── trained/                # 训练产出
├── runs/                       # 运行记录
├── configs/                    # 配置文件
├── docs/                       # 文档
├── scripts/                    # 脚本
└── tests/                      # 跨端测试
```

---

## 三、CLI 命令总览

### 3.1 命令列表

| 命令 | 功能 | 状态 |
|------|------|------|
| `odp-init` | 项目初始化 | ✅ 完成 |
| `odp-reset` | 项目重置 | ✅ 完成 |
| `odp-transform` | 数据格式转换 + 划分 | ✅ 完成 |
| `odp-validate` | 数据集质量验证 | ✅ 完成 |
| `odp-gen-config` | 配置模板生成 | ✅ 完成 |
| `odp-train` | 模型训练 | ✅ 完成 |
| `odp-infer` | 模型推理 | ✅ 完成 |
| `odp-val` | 模型评估 | ✅ 完成 |

### 3.2 命令详细说明

#### odp-init - 项目初始化

**功能**: 初始化项目目录结构，检查原始数据状态

**用法**:
```bash
odp-init [--skip-env-check] [-v]
```

**参数**:
- `--skip-env-check`: 跳过环境信息检查
- `-v, --verbose`: 详细输出

**退出码**:
- 0: 成功
- 1: 失败

**示例**:
```bash
# 初始化项目
odp-init

# 跳过环境检查
odp-init --skip-env-check
```

---

#### odp-reset - 项目重置

**功能**: 安全清理运行时产物，支持双层防护

**用法**:
```bash
odp-reset [--yes] [--force] [--dry-run]
```

**参数**:
- `--yes`: 真正执行删除（默认为dry-run）
- `--force`: 跳过交互确认（仅`--yes`时有效）
- `--dry-run`: 显式dry-run模式

**安全机制**:
- 默认dry-run，不删除任何文件
- 双层防护（Allowlist + Denylist）
- 交互式确认（输入"RESET"）
- 受保护目录检查

**退出码**:
- 0: dry-run完成/用户取消/删除成功
- 1: 删除部分失败
- 2: 删除全部失败/参数错误/防护拦截

**示例**:
```bash
# 预览要删除的文件
odp-reset

# 真正执行删除
odp-reset --yes

# 跳过交互确认（CI场景）
odp-reset --yes --force
```

---

#### odp-transform - 数据格式转换

**功能**: 将原始数据集转换为YOLO格式并划分

**用法**:
```bash
odp-transform --dataset NAME --format FORMAT [选项]
```

**参数**:
- `--dataset DATASET`: 数据集名称（必填）
- `--format FORMAT`: 标注格式（必填）
  - `pascal_voc`: Pascal VOC XML格式
  - `coco`: COCO JSON格式
  - `yolo`: YOLO TXT格式
- `--task TASK`: 任务类型（默认detect）
- `--train-rate RATE`: 训练集比例（默认0.8）
- `--val-rate RATE`: 验证集比例（默认0.1）
- `--classes CLASSES`: 类名列表
- `--seed SEED`: 随机种子（默认1210）
- `--split-strategy STRATEGY`: 划分策略
  - `random`: 随机划分
  - `stratified`: 分层划分
  - `stratified_multilabel`: 多标签分层
- `--overwrite`: 覆盖已有输出
- `--coco-cls91to80`: COCO格式使用91->80类映射

**示例**:
```bash
# VOC格式转换
odp-transform --dataset safety_helmet --format pascal_voc

# COCO格式转换
odp-transform --dataset my_data --format coco --classes person car bike

# 指定划分策略
odp-transform --dataset my_data --format yolo --split-strategy stratified
```

---

#### odp-validate - 数据集验证

**功能**: 验证数据集质量，生成质检报告

**用法**:
```bash
odp-validate (--dataset NAME | --yaml PATH) [选项]
```

**参数**:
- `--dataset DATASET`: 数据集名称
- `--yaml YAML`: dataset.yaml路径
- `--task TASK`: 任务类型
- `--check-images`: 开启图像完整性检查
- `--no-profile`: 跳过画像
- `--operator OPERATOR`: 操作人
- `-v, --verbose`: 详细输出

**检查项（14项）**:
1. yaml_schema: YAML字段校验
2. pair_existence: 图像-标签配对检查
3. label_format: 标签格式检查
4. split_uniqueness: 跨划分唯一性检查
5. bbox_within_image: 边界框越界检查
6. box_geometry: 边界框几何检查
7. duplicate_annotations: 重复标注检查
8. annotation_coverage: 标注覆盖率检查
9. orphan_labels: 孤儿标签检查
10. stem_collision: 文件名冲突检查
11. split_presence: 划分存在性检查
12. class_presence: 类别存在性检查
13. class_balance: 类别平衡检查
14. image_integrity: 图像完整性检查

**退出码**:
- 0: PASS/仅INFO
- 1: 有WARNING
- 2: 有ERROR
- 3: 工具异常

**示例**:
```bash
# 验证数据集
odp-validate --dataset my_dataset

# 指定YAML路径
odp-validate --yaml data/processed/my_dataset.yaml

# 开启图像完整性检查
odp-validate --dataset my_dataset --check-images
```

---

#### odp-gen-config - 配置模板生成

**功能**: 生成运行配置YAML模板

**用法**:
```bash
odp-gen-config {train|val|infer} [-o OUTPUT] [--overwrite]
```

**参数**:
- `train|val|infer`: 配置类型（必填）
- `-o OUTPUT`: 输出路径
- `--overwrite`: 覆盖已有文件

**示例**:
```bash
# 生成训练配置
odp-gen-config train

# 生成验证配置
odp-gen-config val -o configs/val.yaml

# 生成推理配置
odp-gen-config infer --overwrite
```

---

#### odp-train - 模型训练

**功能**: 执行YOLO模型训练

**用法**:
```bash
odp-train [--config CONFIG] [选项]
```

**参数**:
- `--config CONFIG`: 训练配置YAML文件路径
- `--model MODEL`: 模型权重或结构文件
- `--data DATA`: 数据集名或dataset YAML路径
- `--epochs EPOCHS`: 训练轮数
- `--imgsz IMGSZ`: 输入图像尺寸
- `--batch BATCH`: 批大小（支持-1/0-1.0）
- `--device DEVICE`: 训练设备（0/cpu/mps）
- `--workers WORKERS`: 数据加载线程数
- `--seed SEED`: 随机种子
- `--experiment-name NAME`: 实验备注名
- `--dry-run`: 只输出配置，不训练
- `--skip-validate`: 跳过训练前数据校验
- `--fail-on-warning`: 数据校验WARNING时阻塞训练
- `--no-archive`: 不归档权重到models/trained/
- `-v, --verbose`: 详细输出

**训练流程**:
1. 配置加载与合并
2. 环境快照
3. 训练前数据集质检（可选）
4. 模型加载
5. 执行训练
6. 指标提取
7. 权重归档
8. 训练曲线图生成
9. 审计快照

**示例**:
```bash
# 使用配置文件训练
odp-train --config configs/train.yaml

# 指定参数训练
odp-train --model yolo11n.pt --data dataset.yaml --epochs 100

# dry-run模式
odp-train --config train.yaml --dry-run

# 跳过验证
odp-train --config train.yaml --skip-validate
```

---

#### odp-infer - 模型推理

**功能**: 执行YOLO模型推理

**用法**:
```bash
odp-infer [--yaml YAML] [选项]
```

**参数**:
- `--yaml YAML`: 推理配置YAML文件路径
- `--model MODEL`: 模型权重路径
- `--source SOURCE`: 推理输入源
  - 图片路径
  - 视频路径
  - 目录路径
  - 摄像头ID（0）
  - RTSP/HTTP流
- `--conf CONF`: 置信度阈值
- `--iou IOU`: NMS IoU阈值
- `--imgsz IMGSZ`: 输入图像尺寸
- `--device DEVICE`: 设备（自动检测CUDA>MPS>CPU）
- `--task TASK`: 任务类型
- `--save/--no-save`: 保存结果图片
- `--show/--no-show`: 显示推理结果
- `-o OUTPUT_DIR`: 输出目录
- `--experiment-name NAME`: 实验名称
- `-v, --verbose`: 详细输出

**推理模式**:
1. **图片推理**: 上传图片 → 检测 → 保存结果
2. **视频推理**: 视频文件 → 逐帧检测 → 保存结果
3. **摄像头推理**: 实时检测 → 窗口显示（按q退出）

**自动设备检测**:
- CUDA: NVIDIA GPU
- MPS: Apple Silicon
- CPU: 默认回退

**示例**:
```bash
# 图片推理
odp-infer --model best.pt --source image.jpg

# 视频推理
odp-infer --model best.pt --source video.mp4

# 摄像头实时推理
odp-infer --model best.pt --source 0

# 目录批量推理
odp-infer --model best.pt --source ./images/ --save

# 指定设备
odp-infer --model best.pt --source image.jpg --device mps
```

---

#### odp-val - 模型评估

**功能**: 执行YOLO模型评估

**用法**:
```bash
odp-val [--yaml YAML] [选项]
```

**参数**:
- `--yaml YAML`: 评估配置YAML文件路径
- `--model MODEL`: 模型权重路径
- `--data DATA`: 数据集YAML路径
- `--task TASK`: 任务类型
- `--conf CONF`: 置信度阈值
- `--iou IOU`: NMS IoU阈值
- `--device DEVICE`: 设备
- `--half`: 使用半精度评估
- `--plots`: 生成评估图表
- `--experiment-name NAME`: 实验名称
- `-v, --verbose`: 详细输出

**评估指标**:
- mAP50: 平均精度（IoU=0.5）
- mAP50-95: 平均精度（IoU=0.5:0.95）
- Precision: 精确率
- Recall: 召回率

**示例**:
```bash
# 评估模型
odp-val --model best.pt --data dataset.yaml

# 使用配置文件
odp-val --yaml configs/val.yaml

# 生成评估图表
odp-val --model best.pt --data dataset.yaml --plots
```

---

## 四、核心模块详解

### 4.1 common/ - 公共基础设施

**职责**: 提供整个平台共享的工具类

| 模块 | 功能 |
|------|------|
| paths.py | 路径管理SSoT（marker file定位、路径常量） |
| logging_utils.py | 命名Logger架构（彩色控制台+文件日志） |
| string_utils.py | CJK字符宽度感知、表格格式化 |
| system_utils.py | 系统信息采集（CPU/GPU/内存） |
| performance_utils.py | 计时装饰器（@time_it） |
| config_log.py | 配置溯源日志 |
| model_path.py | 模型路径解析 |
| dataset_path.py | 数据集路径解析 |
| result.py | 训练结果数据结构 |
| audit_utils.py | 审计上下文采集 |
| constants.py | 常量定义 |
| registry_utils.py | 模块自动发现 |
| log_rename.py | 日志文件重命名 |
| plot_style.py | matplotlib学术风格 |

**关键设计**:
- 命名Logger架构：`od_platform` 为根logger
- marker file定位：`.odp-workspace` 标记项目根
- 单向无环依赖：common不依赖其他模块

---

### 4.2 data_pipeline/ - 数据流水线

**职责**: 数据集格式转换和划分

**子模块**:
- `convert/`: 格式转换（VOC/COCO/YOLO）
- `split/`: 数据集划分（随机/分层/多标签分层）
- `orchestrator.py`: 流水线编排

**转换器注册表**:
```python
@register("pascal_voc", supported_tasks=("detect",))
def convert_voc_to_yolo(input_dir, output_labels_dir, options):
    ...
```

**划分策略**:
- `random`: 随机划分
- `stratified`: 按主类别分层
- `stratified_multilabel`: 贪心多标签分层

**关键特性**:
- 注册表模式：加新格式只需加一个文件
- 固定种子：划分结果可复现
- 类别平衡报告：划分前展示类别分布

---

### 4.3 validate_dataset/ - 数据验证

**职责**: 数据集质量检查

**检查项**（14项）:
1. yaml_schema: YAML字段校验
2. pair_existence: 图像-标签配对
3. label_format: 标签格式校验
4. split_uniqueness: 跨划分唯一性
5. bbox_within_image: 边界框越界
6. box_geometry: 退化框/极端宽高比
7. duplicate_annotations: 重复标注
8. annotation_coverage: 标注覆盖率
9. orphan_labels: 孤儿标签
10. stem_collision: 文件名冲突
11. split_presence: 划分存在性
12. class_presence: 类别存在性
13. class_balance: 类别平衡
14. image_integrity: 图像完整性

**产物**:
- JSON报告
- Markdown报告
- 建议文件
- 审计日志

---

### 4.4 runtime_config/ - 运行配置

**职责**: Pydantic配置管理

**配置类**:
- `BaseConfig`: 基础配置（15个共享字段）
- `YOLOTrainConfig`: 训练配置（52个字段）
- `YOLOValConfig`: 验证配置（11个字段）
- `YOLOInferConfig`: 推理配置（17个字段）

**多源合并**:
```
DEFAULT → YAML → CLI → RUNTIME
```

**溯源链**:
```python
config.metadata["batch"].chain_str()
# 输出: "64(CLI) ← 32(YAML) ← 16(DEFAULT)"
```

---

### 4.5 training/ - 模型训练

**职责**: 训练流程编排

**核心流程**:
1. 配置加载与合并
2. 环境快照
3. 训练前数据集质检
4. 模型加载
5. 执行训练
6. 指标提取
7. 权重归档
8. 训练曲线图生成
9. 审计快照

**归档功能**:
- SHA256文件完整性校验
- manifest.json归档清单
- config_snapshot.json配置快照
- 训练曲线图归档

**训练曲线图**:
- 6个子图：分项损失、总损失、Precision/Recall、mAP、学习率、每轮耗时
- 学术出版风格
- 峰值自动标注

---

### 4.6 evaluation/ - 模型评估

**职责**: 评估流程编排

**核心特性**：
- 复用D6基础设施
- 评估不归档（产出是指标报告，不是新权重）
- fail-fast：权重找不到立即报错

**评估指标**:
- mAP50
- mAP50-95
- Precision
- Recall

---

### 4.7 inference/ - 推理服务

**职责**: 推理流程编排

**核心组件**:
- `InferService`: 推理服务编排器
- `InferResult`: 推理结果
- `CancelToken`: 取消令牌
- `InferHooks`: 钩子系统
- `OutputSink`: 输出适配器

**推理模式**:
1. 图片推理：单张/批量
2. 视频推理：逐帧检测
3. 摄像头推理：实时显示

**自动设备检测**:
- CUDA → MPS → CPU

---

### 4.8 visualization/ - 可视化

**职责**: 检测结果美化

**核心组件**:
- `BeautifyVisualizer`: 美化可视化器
- `DrawStyle`: 绘制样式
- `Detection`: 检测结果
- `RoundedRect`: 圆角矩形绘制
- `PillowTextRenderer`: Pillow文本渲染

**特性**:
- cv2画框 + Pillow画文本
- 支持中英文标签
- 圆角矩形
- 标签映射
- 文本尺寸缓存

---

### 4.9 frame_source/ - 帧输入源

**职责**: 统一帧输入抽象

**支持的输入源**:
- `ImageSource`: 单张/多张图片
- `VideoSource`: 视频文件
- `CameraSource`: 摄像头

**工厂函数**:
```python
source = create_frame_source("image.jpg")  # 自动创建ImageSource
source = create_frame_source("video.mp4")  # 自动创建VideoSource
source = create_frame_source(0)            # 自动创建CameraSource
```

---

### 4.10 data_cleaning/ - 数据清洗

**职责**: 数据集清洗

**清洗策略**:
- `bbox`: 裁剪越界边界框
- `geometry`: 删除退化框
- `duplicate`: 删除重复标注
- `orphan`: 删除孤儿标签

**安全机制**:
- dry-run模式
- 备份原始文件
- 生成清洗清单

---

## 五、配置管理

### 5.1 配置文件位置

```
configs/
├── runtime/
│   ├── train.yaml    # 训练配置
│   ├── val.yaml      # 验证配置
│   └── infer.yaml    # 推理配置
└── datasets/
    └── *.yaml        # 数据集配置
```

### 5.2 配置生成

```bash
# 生成训练配置模板
odp-gen-config train

# 生成验证配置模板
odp-gen-config val

# 生成推理配置模板
odp-gen-config infer
```

### 5.3 配置示例

**训练配置** (train.yaml):
```yaml
# 核心参数
model: yolo11n.pt
data: data/processed/my_dataset.yaml
task: detect
experiment_name: my_experiment

# 训练控制
epochs: 100
batch: 16
imgsz: 640

# 输出配置
project: runs/train
name: my_experiment
exist_ok: true
```

---

## 六、数据管理

### 6.1 数据集结构

```
data/
├── raw/                    # 原始数据（只读）
│   └── my_dataset/
│       ├── images/         # 图片目录
│       ├── annotations/    # 标注目录
│       └── labels/         # 标签目录
└── processed/              # 处理后的数据集
    └── my_dataset/
        ├── train/
        │   ├── images/
        │   └── labels/
        ├── val/
        │   ├── images/
        │   └── labels/
        └── dataset.yaml
```

### 6.2 数据流转

```
原始数据 → 格式转换 → 数据划分 → 数据验证 → 训练
  (raw)    (convert)    (split)   (validate)  (train)
```

### 6.3 数据验证

```bash
# 验证数据集
odp-validate --dataset my_dataset

# 查看报告
cat runs/data_validation/latest/report.json
```

---

## 七、模型管理

### 7.1 模型目录

```
models/
├── pretrained/        # 预训练权重（只读）
│   ├── yolo11n.pt
│   └── yolo11l.pt
└── trained/           # 训练产出
    └── train-1/
        ├── train-1-best.pt
        ├── train-1-last.pt
        ├── manifest.json
        └── odp_audit.json
```

### 7.2 模型训练

```bash
# 训练模型
odp-train --config configs/train.yaml

# 查看训练结果
ls runs/training/train-1/
```

### 7.3 模型评估

```bash
# 评估模型
odp-val --model models/trained/train-1/train-1-best.pt --data dataset.yaml
```

### 7.4 模型推理

```bash
# 图片推理
odp-infer --model models/trained/train-1/train-1-best.pt --source image.jpg

# 摄像头推理
odp-infer --model models/trained/train-1/train-1-best.pt --source 0
```

---

## 八、日志系统

### 8.1 日志架构

- 命名Logger：`od_platform` 为根logger
- 彩色控制台：使用colorlog
- 文件日志：保存到`apps/platform/logging/`

### 8.2 日志级别

- DEBUG: 调试信息
- INFO: 普通信息
- WARNING: 警告
- ERROR: 错误
- CRITICAL: 严重错误

### 8.3 日志示例

```
2026-07-08 19:27:59 [INFO    ] service.py:152 │ 自动检测设备: mps
2026-07-08 19:27:59 [INFO    ] service.py:154 │ ============================================================
2026-07-08 19:27:59 [INFO    ] service.py:155 │ 开始 YOLO 推理 (task=detect)
```

---

## 九、测试

### 9.1 测试覆盖率

| 模块 | 测试文件 | 测试数量 |
|------|----------|----------|
| common/ | test_paths.py, test_string_utils.py, test_performance_utils.py, test_reset_project.py | 91 |
| training/ | test_training.py | 8 |
| evaluation/ | test_evaluation.py | 3 |
| inference/ | test_inference.py | 13 |
| **总计** | **8个文件** | **118个** |

### 9.2 运行测试

```bash
# 运行所有测试
python -m pytest apps/platform/tests/ -v

# 运行特定模块测试
python -m pytest apps/platform/tests/test_common/ -v

# 生成覆盖率报告
python -m pytest --cov=od_platform --cov-report=html
```

### 9.3 测试通过率

```
118 passed in 0.74s
```

---

## 十、开发规范

### 10.1 Git提交规范

```
<type>(<scope>): <subject>

类型：
- feat: 新功能
- fix: 修复bug
- docs: 文档更新
- style: 代码格式
- refactor: 重构
- test: 测试相关
- chore: 构建/工具相关

示例：
feat(后端): 实现数据集列表API
fix(前端): 修复训练曲线显示问题
```

### 10.2 分支策略

```
main                    # 生产分支
├── dev                 # 开发主分支
│   ├── feature/xxx     # 功能分支
│   ├── fix/xxx         # 修复分支
│   └── ...
├── release/*           # 发布分支
└── hotfix/*            # 紧急修复
```

### 10.3 代码规范

**Python**:
- 使用Python 3.10+语法
- 类型标注：`str | None` 而非 `Optional[str]`
- 文档字符串：每个公共函数都要有

**TypeScript**:
- 使用TypeScript
- 组件命名：PascalCase
- 函数命名：camelCase

### 10.4 测试规范

- 单元测试覆盖率 ≥ 80%
- API接口测试覆盖率 100%
- 每个PR必须通过测试

---

## 十一、部署

### 11.1 环境准备

```bash
# 创建conda环境
conda create -n odplat python=3.12
conda activate odplat

# 安装依赖
pip install -e ./apps/platform
```

### 11.2 启动服务

```bash
# 项目初始化
odp-init

# 验证数据集
odp-validate --dataset my_dataset

# 训练模型
odp-train --config configs/train.yaml

# 模型推理
odp-infer --model best.pt --source image.jpg
```

---

## 十二、常见问题

### 12.1 安装问题

**问题**: pip install失败
**解决**: 检查Python版本 ≥ 3.10，检查网络连接

### 12.2 训练问题

**问题**: CUDA内存不足
**解决**: 减小batch size，使用`--batch -1`自动批

### 12.3 推理问题

**问题**: 找不到模型文件
**解决**: 使用绝对路径或放在models/trained/目录下

---

## 十三、版本历史

| 版本 | 日期 | 功能 |
|------|------|------|
| 0.1.0 | 2026-07-08 | D1-D8全部完成 |

---

## 十四、联系方式

- 项目地址: /Volumes/MAC/doc/university/实习/ODPlatform-Dev
- 问题反馈: 待定

---

*ODPlatform 功能说明书 · v1.0 · 2026-07-08*
