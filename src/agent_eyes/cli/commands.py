"""Agent Eyes CLI (spec section 18).

A backup / debug entry point. It reuses the exact same Core logic as the GUI
and gateway — no parallel business logic.

Commands:
  agent-eyes gui                             launch the GUI configuration center
  agent-eyes serve [--host H] [--port P]     start the local gateway
  agent-eyes config                          print a key-safe config summary
  agent-eyes test [--target vision|main|full]   connectivity tests
  agent-eyes cost                            print cost statistics
  agent-eyes extract <image> [<image> ...]   run the vision pipeline on a file
                  [--vision-level low|standard|high]
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from .. import LOCAL_BASE_HOST, LOCAL_BASE_PORT
from ..config.settings import get_settings
from ..core.router import build_context
from ..core.vision_levels import ALL_LEVELS


def _print(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------------------
def cmd_gui(args: argparse.Namespace) -> int:
    """Launch the GUI configuration center.

    tkinter may be unavailable on some minimal Python installs (e.g. certain
    headless environments). We detect that and print a clear hint instead of a
    raw traceback.
    """
    try:
        import tkinter  # noqa: F401
    except ImportError:
        _print("[Agent Eyes] 未找到 tkinter。GUI 需要带 tkinter 的 Python 环境。")
        _print("提示：")
        _print("  - Windows / macOS 官方 Python 安装包默认含 tkinter。")
        _print("  - Linux 请安装 python3-tk (Debian/Ubuntu) 或 python3-tkinter (Fedora)。")
        _print("  - 也可改用 CLI: agent-eyes serve 启动网关，agent-eyes config 查看配置。")
        return 1
    # Import lazily so `agent-eyes serve` / `config` etc. don't pay the GUI import cost.
    from ..gui.app import launch

    _print("[Agent Eyes] 启动 GUI 配置中心 ...")
    try:
        launch()
    except KeyboardInterrupt:
        _print("\n[Agent Eyes] 已退出。")
    except Exception as exc:  # noqa: BLE001 - never leak a raw traceback to the user
        _print(f"[Agent Eyes] GUI 启动失败: {type(exc).__name__}: {exc}")
        return 1
    return 0


# ---------------------------------------------------------------------------
def cmd_serve(args: argparse.Namespace) -> int:
    from ..gateway.openai_gateway import run

    settings = get_settings(reload=True)
    host = args.host or settings.local_host
    port = args.port or settings.local_port
    # Optional per-run tool-mode override (persists for this process only).
    if getattr(args, "tool_mode", None):
        from ..core.tool_guard import normalize_tool_mode
        settings.tool_mode = normalize_tool_mode(args.tool_mode)
    _print(f"[Agent Eyes] 启动本地网关: http://{host}:{port}/v1")
    _print(f"[Agent Eyes] 本地 Model: {settings.local_model}")
    _print(f"[Agent Eyes] 视觉识别强度: {settings.vision_level}")
    _print(f"[Agent Eyes] 工具模式: {settings.tool_mode}")
    _print("[Agent Eyes] 按 Ctrl+C 停止。")
    try:
        run(host=host, port=port)
    except KeyboardInterrupt:
        _print("\n[Agent Eyes] 已停止。")
    except OSError as exc:
        _print(f"[Agent Eyes] 启动失败: {exc}")
        if "10048" in str(exc) or "98" in str(exc) or "Address already in use" in str(exc):
            _print("提示：端口被占用。请更换端口 (--port) 或关闭占用该端口的程序。")
        return 1
    return 0


def cmd_config(args: argparse.Namespace) -> int:
    settings = get_settings(reload=True)
    _print(settings.summary())
    return 0


def cmd_test(args: argparse.Namespace) -> int:
    target = args.target or "full"
    settings = get_settings(reload=True)
    ok = True

    if target in ("vision", "full"):
        ok &= _test_vision(settings)
    if target in ("main", "full"):
        ok &= _test_main(settings)
    if target == "full":
        ok &= _test_local_gateway(settings)
    _print("\n测试结果: " + ("通过 ✓" if ok else "存在失败 ✗"))
    return 0 if ok else 1


def _test_vision(settings) -> bool:
    _print("\n[1/3] 测试视觉模型连接...")
    if not settings.vision.is_configured():
        _print("  ✗ 视觉模型未配置完整 (需要 api_key + base_url + model)。")
        return False
    from ..providers.vision_provider import make_vision_provider

    prov = make_vision_provider(settings.vision)
    prov.timeout = min(settings.vision_timeout, 15.0)
    try:
        # Minimal non-vision ping: a trivial text message.
        res = prov.complete(
            [{"role": "user", "content": "ping"}], max_tokens=8, temperature=0.0
        )
        _print(f"  ✓ 连接成功。模型返回 {res.completion_tokens} tokens。")
        return True
    except Exception as exc:  # noqa: BLE001
        _print(f"  ✗ 连接失败: {type(exc).__name__}: {exc}")
        _print("  提示: 检查 API Key / Base URL / Model / 网络代理。")
        return False


def _test_main(settings) -> bool:
    _print("\n[2/3] 测试主模型连接...")
    if not settings.main.is_configured():
        _print("  ✗ 主模型未配置完整 (需要 api_key + base_url + model)。")
        return False
    from ..providers.main_provider import make_main_provider

    prov = make_main_provider(settings.main)
    prov.timeout = min(settings.main_timeout, 20.0)
    try:
        res = prov.forward(
            [{"role": "user", "content": "请回复: ok"}],
            max_tokens=8,
            temperature=0.0,
        )
        _print(f"  ✓ 连接成功。返回: {res.content[:40]!r}")
        return True
    except Exception as exc:  # noqa: BLE001
        _print(f"  ✗ 连接失败: {type(exc).__name__}: {exc}")
        _print("  提示: 检查 API Key / Base URL / Model / 网络代理。")
        return False


def _test_local_gateway(settings) -> bool:
    import httpx

    _print("\n[3/3] 测试本地网关 (要求已 agent-eyes serve)...")
    url = f"http://{settings.local_host}:{settings.local_port}/v1/health"
    try:
        with httpx.Client(timeout=5.0, trust_env=False) as c:
            r = c.get(url)
        if r.status_code == 200:
            _print(f"  ✓ 本地网关在线: {r.json()}")
            return True
        _print(f"  ✗ 网关返回 HTTP {r.status_code}")
        return False
    except Exception as exc:  # noqa: BLE001
        _print(f"  ✗ 无法连接本地网关: {type(exc).__name__}")
        _print("  提示: 1) 是否已运行 agent-eyes serve？")
        _print("        2) Base URL 是否 http://127.0.0.1:8866/v1 ？")
        _print("        3) 防火墙是否拦截端口？")
        _print("        4) 代理软件是否错误代理 127.0.0.1？")
        return False


def cmd_cost(args: argparse.Namespace) -> int:
    settings = get_settings(reload=True)
    ctx = build_context(settings)
    _print("=== Agent Eyes 成本统计 ===")
    _print(f"今日成本: {ctx.cost.today_cost():.6f} CNY")
    _print(f"累计成本: {ctx.cost.cumulative_cost():.6f} CNY")
    if settings.budget.soft_budget:
        _print(f"软预算: {settings.budget.soft_budget} CNY")
        if ctx.cost.near_soft_budget():
            _print("  ⚠ 接近软预算，建议改用低成本或标准视觉强度。")
    if settings.budget.hard_budget:
        _print(f"硬预算: {settings.budget.hard_budget} CNY")
        if ctx.cost.hard_budget_exceeded():
            _print("  ⛔ 已超硬预算，高精度视觉调用被阻止。")
    _print(f"\n最近调用日志 ({ctx.logger.path}):")
    for entry in ctx.logger.read_recent(limit=10):
        role = entry.get("role", "?")
        ok = "✓" if entry.get("success") else "✗"
        cost = entry.get("cost_cny", 0)
        pt = entry.get("prompt_tokens", 0)
        ct = entry.get("completion_tokens", 0)
        _print(f"  {entry.get('timestamp','')} [{role}] {ok} in={pt} out={ct} cost={cost}")
    return 0


def cmd_extract(args: argparse.Namespace) -> int:
    if not args.image:
        _print("用法: agent-eyes extract <image> [<image> ...]")
        return 2
    settings = get_settings(reload=True)
    if args.vision_level:
        try:
            settings.set_vision_level(args.vision_level)
        except ValueError as exc:
            _print(f"错误: {exc}")
            return 2
    ctx = build_context(settings)
    _print(f"[Agent Eyes] 视觉识别强度: {settings.vision_level}")
    _print(f"[Agent Eyes] 处理 {len(args.image)} 张图片...")
    result = ctx.router.pipeline.debug_extract(args.image)
    if result.get("error"):
        _print(f"✗ 失败: {result['error']}")
        return 1
    _print("✓ 视觉上下文包:")
    print(json.dumps(result.get("packet"), ensure_ascii=False, indent=2))
    if result.get("used_cache"):
        _print("(命中缓存)")
    if result.get("overreach_blocked"):
        _print("(检测到越权并已拦截/清理)")
    return 0


# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="agent-eyes",
        description="Agent Eyes — 本地 AI 视觉网关 (V1.0)",
    )
    sub = p.add_subparsers(dest="command", required=True)

    g = sub.add_parser("gui", help="启动 GUI 配置中心")
    g.set_defaults(func=cmd_gui)

    s = sub.add_parser("serve", help="启动本地网关")
    s.add_argument("--host", default=None)
    s.add_argument("--port", type=int, default=None)
    s.add_argument(
        "--tool-mode",
        default=None,
        choices=["passthrough", "block_fake_text_only", "disabled"],
        help="工具处理模式 (默认 block_fake_text_only: 透传真实工具调用+拦截伪工具文本)",
    )
    s.set_defaults(func=cmd_serve)

    c = sub.add_parser("config", help="查看配置摘要 (不显示完整 Key)")
    c.set_defaults(func=cmd_config)

    t = sub.add_parser("test", help="测试视觉模型 / 主模型 / 本地网关")
    t.add_argument("--target", choices=["vision", "main", "full"], default="full")
    t.set_defaults(func=cmd_test)

    co = sub.add_parser("cost", help="查看成本统计")
    co.set_defaults(func=cmd_cost)

    e = sub.add_parser("extract", help="对本地图片单独生成视觉上下文 (调试)")
    e.add_argument("image", nargs="*")
    e.add_argument(
        "--vision-level",
        choices=list(ALL_LEVELS) + ["compact", "balanced", "rich"],
        default=None,
        help="视觉识别强度 (low/standard/high 或 compact/balanced/rich)",
    )
    e.set_defaults(func=cmd_extract)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
