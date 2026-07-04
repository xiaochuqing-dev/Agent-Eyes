"""Offline tests for current-turn structured image attachment recognition."""

from __future__ import annotations

import base64
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agent_eyes.utils.image import (  # noqa: E402
    ImageFetchError,
    resolve_all_images,
    scan_last_user_image_attachments,
)
from agent_eyes.config.settings import LOG_DEBUG, Settings  # noqa: E402
from agent_eyes.core.cost import CostTracker  # noqa: E402
from agent_eyes.core.router import Router  # noqa: E402
from agent_eyes.logs.usage_logger import UsageLogger  # noqa: E402


PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+M8AAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
)
DATA_URL = "data:image/png;base64," + base64.b64encode(PNG).decode("ascii")


def check(name: str, condition: bool) -> None:
    if not condition:
        raise AssertionError(name)
    print(f"  [PASS] {name}")


def main() -> int:
    print("Agent Eyes — 离线图片附件兼容测试")

    canonical = scan_last_user_image_attachments([{
        "role": "user",
        "content": [{"type": "input_image", "image_url": DATA_URL}],
    }])
    check("input_image被识别", len(canonical.blocks) == 1)
    check("记录input_image来源", canonical.source_types == ["input_image"])

    base64_source = scan_last_user_image_attachments([{
        "role": "user",
        "content": [{
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/png",
                "data": base64.b64encode(PNG).decode("ascii"),
            },
        }],
    }])
    check("base64 source被归一化", len(base64_source.blocks) == 1)
    check("base64 source可解析", len(resolve_all_images(base64_source.blocks)) == 1)

    with tempfile.TemporaryDirectory() as tmp:
        image_path = Path(tmp) / "attachment.png"
        image_path.write_bytes(PNG)
        local = scan_last_user_image_attachments([{
            "role": "user",
            "content": "看图",
            "attachments": [{
                "content_type": "image/png",
                "file_path": str(image_path),
            }],
        }])
        check("附件卡片本地路径被识别", len(local.blocks) == 1)
        refs = resolve_all_images(local.blocks)
        check("本地图片可读取", len(refs) == 1 and refs[0].data)
        check("诊断不暴露完整路径", str(image_path) not in refs[0].source_repr)

        bad_path = scan_last_user_image_attachments([{
            "role": "user",
            "attachments": [{
                "content_type": "image/png",
                "file_path": str(Path(tmp) / "missing.png"),
            }],
        }])
        try:
            resolve_all_images(bad_path.blocks)
        except ImageFetchError:
            pass
        else:
            raise AssertionError("不存在的本地图片必须明确报错")
        print("  [PASS] 不存在的本地图片明确报错")

        fake_path = Path(tmp) / "fake.png"
        fake_path.write_text("not an image", encoding="utf-8")
        fake = scan_last_user_image_attachments([{
            "role": "user",
            "attachments": [{
                "content_type": "image/png",
                "file_path": str(fake_path),
            }],
        }])
        try:
            resolve_all_images(fake.blocks)
        except ImageFetchError:
            pass
        else:
            raise AssertionError("非图片字节必须明确报错")
        print("  [PASS] 非图片字节明确报错")

    unsupported = scan_last_user_image_attachments([{
        "role": "user",
        "attachments": [{"content_type": "image/png", "name": "missing.png"}],
    }])
    check("不支持的图片卡片被诊断", bool(unsupported.unsupported_types))
    check("不支持的图片卡片不伪装成纯文本", not unsupported.blocks)

    with tempfile.TemporaryDirectory() as tmp:
        settings = Settings()
        settings.log_mode = LOG_DEBUG
        logger = UsageLogger(settings, path=Path(tmp) / "usage.jsonl")
        router = Router(settings, CostTracker(settings), logger)
        response = router.handle({
            "model": "agent-eyes-main-vision",
            "messages": [{
                "role": "user",
                "attachments": [{"content_type": "image/png", "name": "missing.png"}],
            }],
        })
        check("不支持的图片卡片返回明确错误", response.error_kind == "image_error")
        logs = logger.read_recent()
        route_logs = [entry for entry in logs if "route_state" in entry.get("message", "")]
        check("不支持附件也记录路由诊断", len(route_logs) == 1)
        check("诊断记录unsupported_attachment", "route_decision=unsupported_attachment" in route_logs[0]["message"])

    print("全部图片附件测试通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
