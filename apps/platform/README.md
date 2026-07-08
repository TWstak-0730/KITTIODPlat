# apps/platform - ODPlatform 核心引擎

ODPlatform 的 platform 端包，提供项目初始化、日志、路径、性能计时和运行环境快照等基础能力。

## 安装

```bash
pip install -e ./apps/platform
```

## 使用

安装后可使用 `odp-init` 命令初始化项目目录并输出环境信息：

```bash
odp-init
```

## 开发

```bash
# 安装开发依赖
pip install -e "./apps/platform[dev]"

# 运行测试
pytest
```
