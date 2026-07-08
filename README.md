# ODPlatform

目标检测开发平台（Object Detection Platform）

## 项目简介

ODPlatform 是一个通用目标检测开发平台，覆盖从数据接入、格式转换、训练、评估到推理的全流程。

## 项目结构

```
ODPlatform/
├── .odp-workspace          # 项目根标记文件
├── pyproject.toml          # 仓库级工具配置
├── apps/                   # 多端归类层
│   ├── platform/           # 核心引擎
│   ├── web-backend/        # Web后端
│   ├── web-frontend/       # Web前端
│   └── desktop/            # 桌面端
├── data/                   # 共享数据
│   ├── raw/                # 原始数据（只读）
│   └── processed/          # 处理后的数据集
├── models/                 # 共享权重
│   ├── pretrained/         # 预训练权重
│   └── trained/            # 训练产出
├── runs/                   # 训练运行记录
├── configs/                # 运行配置
├── docs/                   # 项目文档
├── scripts/                # 开发期入口脚本
└── tests/                  # 跨端测试
```

## 快速开始

### 环境准备

```bash
# 激活conda环境
conda activate odplat

# 安装platform（开发模式）
pip install -e ./apps/platform
```

### 使用CLI命令

```bash
# 初始化项目
odp-init

# 数据格式转换
odp-transform --source data/raw/my_dataset --format voc

# 数据验证
odp-validate --data data/processed/my_dataset

# 训练模型
odp-train --config configs/train.yaml

# 模型推理
odp-infer --model models/trained/best.pt --source image.jpg
```

## 开发规范

### Git提交规范

```
<type>(<scope>): <subject>

feat(后端): 实现数据集列表API
fix(前端): 修复训练曲线显示问题
docs(测试): 补充API测试文档
```

### 分支策略

```
main                    # 生产分支
├── dev                 # 开发主分支
│   ├── feature/xxx     # 功能分支
│   ├── fix/xxx         # 修复分支
│   └── ...
├── release/*           # 发布分支
└── hotfix/*            # 紧急修复
```

## 团队成员

| 角色 | 成员 | 职责 |
|------|------|------|
| 成员A | 待确认 | 后端核心API |
| 成员B | 待确认 | 后端推理训练 |
| 成员C | 待确认 | 前端基础数据 |
| 成员D | 待确认 | 前端训练推理 |
| 成员E | 待确认 | 桌面端应用 |
| 成员F | 待确认 | 测试与集成 |

## 许可证

MIT License
