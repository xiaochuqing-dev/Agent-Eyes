"""Proxy resolution for the second link (Agent Eyes -> providers).

Spec section 16. The local gateway (first link) never uses a proxy. Each
provider config independently selects a network mode:

    direct  -> no proxy (force trust_env=False)
    system  -> follow system proxy env (trust_env=True)
    manual  -> use the user's manual_proxy URL
    none    -> explicitly disable all proxying (trust_env=False, empty env)
"""

from __future__ import annotations

import os
from typing import Any

from ..config.settings import (
    NET_DIRECT,
    NET_MANUAL,
    NET_NONE,
    NET_SYSTEM,
    ProviderConfig,
)


def build_httpx_kwargs(prov: ProviderConfig, timeout: float) -> dict[str, Any]:
    """Return httpx.Client/AsyncClient kwargs for a provider's network mode."""
    kwargs: dict[str, Any] = {"timeout": timeout}
    mode = prov.net_mode
    if mode == NET_DIRECT:
        kwargs["trust_env"] = False
        kwargs["proxy"] = None
    elif mode == NET_NONE:
        # Explicitly drop any proxy env so requests go direct.
        kwargs["trust_env"] = False
        kwargs["proxy"] = None
    elif mode == NET_SYSTEM:
        kwargs["trust_env"] = True
    elif mode == NET_MANUAL:
        kwargs["trust_env"] = False
        if prov.manual_proxy:
            kwargs["proxy"] = prov.manual_proxy
    else:  # defensive default
        kwargs["trust_env"] = False
    return kwargs


def describe_net_mode(prov: ProviderConfig) -> str:
    mode = prov.net_mode
    if mode == NET_DIRECT:
        return "直连 (不使用代理)"
    if mode == NET_NONE:
        return "明确禁用代理"
    if mode == NET_SYSTEM:
        return "跟随系统代理"
    if mode == NET_MANUAL:
        return f"手动代理: {prov.manual_proxy or '(未设置)'}"
    return mode
