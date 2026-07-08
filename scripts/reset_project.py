#!/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  : scripts/reset_project.py
# @Function  : 项目重置的【开发阶段入口】(无需安装 package)
#
# 用法:
#   python scripts/reset_project.py
#   python scripts/reset_project.py --yes
#   python scripts/reset_project.py --yes --force
"""ODPlatform 项目重置入口(开发阶段)"""

import sys
from pathlib import Path

# 从仓库根定位 platform 的 src 目录
REPO_ROOT = Path(__file__).resolve().parent.parent
PLATFORM_SRC = REPO_ROOT / "apps" / "platform" / "src"

# 把 src 加到 sys.path 最前面(优先于已安装版本)
sys.path.insert(0, str(PLATFORM_SRC))

# 导入并运行真正的重置函数
from od_platform.cli.reset_project import main

if __name__ == "__main__":
    sys.exit(main())
