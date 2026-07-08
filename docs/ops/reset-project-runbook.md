# reset_project 运维手册

## 概述

`odp-reset` 是 ODPlatform 的项目重置工具，用于安全清理运行时产物。

## 安装

```bash
pip install -e ./apps/platform
```

## 使用方式

### 方式1: console_script（推荐）

```bash
# dry-run 模式（默认）
odp-reset

# 真正执行删除
odp-reset --yes

# 跳过交互确认（CI 场景）
odp-reset --yes --force
```

### 方式2: 模块调用

```bash
python -m od_platform.cli.reset_project
python -m od_platform.cli.reset_project --yes
```

### 方式3: 开发期入口

```bash
python scripts/reset_project.py
python scripts/reset_project.py --yes
```

## 参数说明

| 参数 | 说明 |
|------|------|
| `--yes` | 真正执行删除。未提供时只执行 dry-run |
| `--force` | 跳过交互式确认。仅在同时提供 `--yes` 时生效 |
| `--dry-run` | 显式执行 dry-run。与 `--yes` 同时给出时以 dry-run 为准 |

## 退出码

| 退出码 | 含义 |
|--------|------|
| 0 | dry-run 完成 / 用户删除 / 删除全部成功 |
| 1 | 删除部分失败 |
| 2 | 删除全部失败 / 参数错误 / 防护拦截 |

## 安全机制

### 默认安全

无 `--yes` 参数时行为等同 dry-run，只扫描展示，不删除任何内容。

### 双层防护

1. **第一层（Allowlist）**：`get_dirs_to_reset()` 返回可安全清理的 6 个目录
2. **第二层（Denylist）**：`is_protected()` 检查每个目标是否受保护

### 交互式确认

执行删除前要求用户精确输入大写 `RESET`。

### git-tracked 文件保留

删除时保留 git 已追踪的文件（如 `runs/README.md`）。

## 删除目标

以下目录会被清理：

| 目录 | 说明 |
|------|------|
| `runs/` | 训练运行记录 |
| `models/checkpoints/` | 模型检查点 |
| `apps/platform/logging/` | 运行日志 |
| `data/train/` | 训练集（临时划分） |
| `data/val/` | 验证集（临时划分） |
| `data/test/` | 测试集（临时划分） |

## 受保护目录

以下目录永远不会被删除：

| 目录 | 说明 |
|------|------|
| `data/raw/` | 原始数据 |
| `models/pretrained/` | 预训练模型 |
| `.git/` | Git 仓库 |
| `apps/` | 应用代码 |
| `docs/` | 文档 |
| `scripts/` | 脚本 |

## 审计日志

每次执行都会生成审计日志，写入 `apps/platform/meta_logging/` 目录。

日志包含：
- 执行时间（UTC）
- 执行用户
- 主机名
- 操作系统
- Python 版本
- Git commit
- 删除的目录列表
- 失败记录

## 故障排查

### 问题：权限错误

**现象**：`❌ 删除失败: [Errno 13] Permission denied`

**解决**：
1. 检查目录权限
2. 使用管理员权限运行
3. 在 Windows 上检查是否只读文件

### 问题：Git 仓库不在项目根目录

**现象**：审计日志中 `git_commit` 为 `unknown`

**解决**：确保在项目根目录运行，且 `.git` 目录存在。

### 问题：编码错误（Windows）

**现象**：输出乱码

**解决**：使用 Windows Terminal 或设置 `PYTHONIOENCODING=utf-8`。
