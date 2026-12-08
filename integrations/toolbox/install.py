#!/usr/bin/env python3
"""把 A 股看板接入「在线工具箱」：安装反向代理 + 工具入口页。

幂等：重复执行不会重复打补丁。可回滚：备份文件为 *.bak.sequoia。

用法：
    sudo python3 install.py            # 安装 + 构建
    sudo python3 install.py --no-build # 只改文件
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLBOX = Path("/root/dshworkspace/aggregation-page")

APP = TOOLBOX / "server" / "app.ts"
INDEX = TOOLBOX / "server" / "index.ts"
PROXY = TOOLBOX / "server" / "proxy.ts"
TOOL_DIR = TOOLBOX / "tools" / "sequoia-x"


def backup(path: Path) -> None:
    bak = path.with_suffix(path.suffix + ".bak.sequoia")
    if path.exists() and not bak.exists():
        shutil.copy2(path, bak)


def patch_app() -> str:
    s = APP.read_text(encoding="utf-8")
    if "createProxy" in s:
        return "app.ts 已打过补丁，跳过"

    anchor_import = "import { createApiRouter } from './api.ts';"
    assert anchor_import in s, "找不到 api 导入行"
    s = s.replace(
        anchor_import,
        anchor_import + "\nimport { createProxy, isProxiedPath } from './proxy.ts';",
        1,
    )

    anchor_opt = "  toolsCount: () => number;"
    assert anchor_opt in s, "找不到 AppOptions.toolsCount"
    s = s.replace(
        anchor_opt,
        anchor_opt
        + "\n  /** A 股看板反向代理目标（如 http://127.0.0.1:8787）；缺省则不挂载 */"
        + "\n  sequoiaDashboard?: string;",
        1,
    )

    anchor_server = "  const server = createServer((req, res) => {"
    assert anchor_server in s, "找不到 createServer"
    s = s.replace(
        anchor_server,
        "  const proxy = options.sequoiaDashboard\n"
        "    ? createProxy(options.sequoiaDashboard)\n"
        "    : undefined;\n"
        + anchor_server,
        1,
    )

    old_branch = (
        "    try {\n"
        "      if (await apiRouter(req, res, url, ip)) {\n"
        "        /* 路由层已写完响应 */\n"
        "      } else {\n"
        "        await serveStatic(req, res, url.pathname, staticOptions);\n"
        "      }"
    )
    new_branch = (
        "    try {\n"
        "      if (proxy && isProxiedPath(url.pathname)) {\n"
        "        await proxy(req, res, url);\n"
        "      } else if (await apiRouter(req, res, url, ip)) {\n"
        "        /* 路由层已写完响应 */\n"
        "      } else {\n"
        "        await serveStatic(req, res, url.pathname, staticOptions);\n"
        "      }"
    )
    assert old_branch in s, "找不到请求分发分支（上游可能已改动）"
    s = s.replace(old_branch, new_branch, 1)

    backup(APP)
    APP.write_text(s, encoding="utf-8")
    return "app.ts 已接入代理分支"


def patch_index() -> str:
    s = INDEX.read_text(encoding="utf-8")
    if "sequoiaDashboard" in s:
        return "index.ts 已打过补丁，跳过"
    anchor = "  ...(existsSync(notFoundPage) ? { notFoundPage } : {}),"
    assert anchor in s, "找不到 createApp 参数收尾"
    s = s.replace(
        anchor,
        "  // A 股看板：默认转发到本机 8787，可用 SEQUOIA_DASHBOARD_URL 覆盖\n"
        "  sequoiaDashboard: process.env['SEQUOIA_DASHBOARD_URL'] ?? 'http://127.0.0.1:8787',\n"
        + anchor,
        1,
    )
    backup(INDEX)
    INDEX.write_text(s, encoding="utf-8")
    return "index.ts 已注入 SEQUOIA_DASHBOARD_URL"


def install_files() -> list[str]:
    done = []
    shutil.copy2(HERE / "server" / "proxy.ts", PROXY)
    done.append(f"已写入 {PROXY}")
    TOOL_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("tool.json", "index.html"):
        shutil.copy2(HERE / "tools" / "sequoia-x" / name, TOOL_DIR / name)
    done.append(f"已写入工具页 {TOOL_DIR}")
    return done


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-build", action="store_true")
    args = ap.parse_args()

    if not TOOLBOX.exists():
        print(f"工具箱目录不存在：{TOOLBOX}")
        return 1

    for line in install_files():
        print("  " + line)
    print("  " + patch_app())
    print("  " + patch_index())

    if args.no_build:
        return 0

    print("  构建中（npm run build）…")
    r = subprocess.run(["npm", "run", "build"], cwd=TOOLBOX, capture_output=True, text=True)
    tail = (r.stdout + r.stderr).strip().splitlines()[-8:]
    print("  " + "\n  ".join(tail))
    if r.returncode != 0:
        print("!! 构建失败；已写入的源文件保留，可修复后重跑")
        return int(r.returncode)
    print("  构建完成")
    return 0


if __name__ == "__main__":
    sys.exit(main())
