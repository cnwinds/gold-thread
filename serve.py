#!/usr/bin/env python3
"""启动 GoldThread 本地数据集控制台。

    python serve.py            # http://127.0.0.1:8765
    python serve.py --port 9000 --no-browser
    python serve.py --host 0.0.0.0 --allow-remote   # 远程访问：需要带 ?token=（启动时打印）

默认只监听回环地址。每次启动生成新的访问令牌，本机打开页面时自动注入。
"""
from __future__ import annotations

import argparse
import ipaddress
import os
import secrets
import sys
import threading
import webbrowser

import uvicorn


def _is_loopback(host: str) -> bool:
    if host in ("localhost",):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--allow-remote", action="store_true",
                        help="允许绑定非回环地址（仍需令牌；远程打开页面要带 ?token=）")
    parser.add_argument("--public-host", action="append", default=[],
                        help="远程访问时浏览器使用的主机名/IP（加入 Host 白名单），可重复")
    args = parser.parse_args()

    remote = not _is_loopback(args.host)
    if remote and not args.allow_remote:
        print(f"[ui] 拒绝启动：--host {args.host} 不是回环地址。确需远程访问请加 --allow-remote。", file=sys.stderr)
        sys.exit(2)

    token = os.environ.get("GT_TOKEN") or secrets.token_urlsafe(24)
    os.environ["GT_TOKEN"] = token
    if remote:
        extra = [h for h in args.public_host if h]
        if args.host not in ("0.0.0.0", "::"):
            extra.append(args.host)
        os.environ["GT_ALLOWED_HOSTS"] = ",".join(extra)

    from server.app import app  # noqa: PLC0415  —— 必须在设置环境变量之后导入

    url = f"http://127.0.0.1:{args.port}" if args.host in ("0.0.0.0", "::") or not remote else f"http://{args.host}:{args.port}"
    if not args.no_browser and not remote:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    print(f"[ui] GoldThread 控制台: {url}")
    if remote:
        print(f"[ui] 远程访问地址: http://<主机>:{args.port}/?token={token}")
        if not args.public_host:
            print("[ui] 提示：用 --public-host <IP或域名> 把远程访问用的主机名加入 Host 白名单")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
