"""Agent Eyes GUI — local configuration center (spec section 17).

This is NOT a chat window. It is a config center that:
  * configures vision + main providers
  * exposes only the single "vision recognition strength" (low/standard/high),
    never the raw detail/preset combo
  * starts/stops the local gateway (in a background thread)
  * shows OpenAI-compatible access info with copy buttons
  * tests vision / main / full link
  * shows per-call and cumulative cost
  * manages privacy / log modes / network proxy / budget

All business logic is delegated to Core (router / vision_pipeline / settings).
The GUI never talks to providers directly except via the Core test helpers.
"""

from __future__ import annotations

import threading
import tkinter as tk
from tkinter import messagebox, scrolledtext, ttk
from typing import Any, Callable

from .. import LOCAL_BASE_URL, LOCAL_DEFAULT_API_KEY, LOCAL_DEFAULT_MODEL
from ..config.settings import (
    ALL_LOG_MODES,
    ALL_NET_MODES,
    ALL_PROGRESS_MODES,
    LOG_DEBUG,
    LOG_FULL,
    LOG_SAFE,
    NET_DIRECT,
    PROGRESS_COMPACT,
    Settings,
    get_settings,
    commit_settings,
)
from ..core.vision_levels import (
    LEVEL_HIGH,
    LEVEL_LOW,
    LEVEL_STANDARD,
    describe_level,
    get_binding,
    ui_label,
)
from ..utils.proxy import describe_net_mode

GATEWAY_PORT = 8866

# --- Color palette (a calm, modern light theme; replaces the washed-out gray) ---
# Centralized so every widget background matches instead of default ttk gray.
COLOR_BG = "#f5f6f8"          # window / frame background
COLOR_CARD = "#ffffff"        # cards / labelframes
COLOR_CARD_BORDER = "#dfe3e8"
COLOR_PRIMARY = "#2563eb"      # buttons / accents
COLOR_PRIMARY_HOVER = "#1d4ed8"
COLOR_TEXT = "#1f2430"
COLOR_MUTED = "#6b7280"
COLOR_OK = "#16a34a"
COLOR_WARN = "#d97706"
COLOR_ERR = "#dc2626"
COLOR_ENTRY_BG = "#ffffff"
COLOR_LOG_BG = "#1e1f24"       # dark log panel for contrast
COLOR_LOG_FG = "#e6e6e6"


class AgentEyesApp:
    """The root GUI controller."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Agent Eyes — 本地视觉网关配置中心")

        self.settings: Settings = get_settings(reload=True)
        self._server_thread: threading.Thread | None = None
        self._server = None  # uvicorn.Server instance once started
        self._server_stop: Callable[[], None] | None = None
        self._gateway_state = "stopped"  # stopped|starting|running|stopping|failed

        self._build_style()  # sets self._font_scale

        # Size the window by the real DPI so it isn't tiny on HiDPI nor
        # bitmap-stretched-blurry. Center it on screen.
        sc = self._font_scale
        w, h = int(820 * sc), int(760 * sc)
        sw = root.winfo_screenwidth()
        sh = root.winfo_screenheight()
        x = max(0, (sw - w) // 2)
        y = max(0, (sh - h) // 3)
        root.geometry(f"{w}x{h}+{x}+{y}")
        root.minsize(int(740 * sc), int(700 * sc))

        self._build_notebook()
        self._build_status_bar()
        self._refresh_from_settings()

    # ------------------------------------------------------------------
    def _build_style(self):
        import sys

        # DPI-aware font sizing: scale a base size by the real DPI factor so text
        # is crisp rather than tiny-on-HiDpi or bitmap-stretched-blurry.
        scale = _system_dpi_scale(self.root)
        base = max(9, int(round(9 * scale)))
        self._font_scale = scale

        def f(size_delta=0, bold=False):
            sz = base + size_delta
            # Use Microsoft YaHei UI on Windows for clean Chinese glyphs.
            family = "Microsoft YaHei UI" if sys.platform == "win32" else "Segoe UI"
            return (family, sz, "bold" if bold else "normal")

        self.font_body = f()
        self.font_title = f(4, bold=True)
        self.font_h2 = f(2, bold=True)
        self.font_mono = ("Consolas", base)

        self.root.option_add("*Font", self.font_body)
        self.root.configure(background=COLOR_BG)

        style = ttk.Style(self.root)
        # 'clam' is the most customizable ttk theme; we recolor it fully.
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        # --- global element colors ---
        style.configure(".", background=COLOR_BG, foreground=COLOR_TEXT, font=self.font_body)
        style.configure("TFrame", background=COLOR_BG)
        style.configure("TLabel", background=COLOR_BG, foreground=COLOR_TEXT)
        style.configure("Muted.TLabel", background=COLOR_BG, foreground=COLOR_MUTED)
        style.configure("Title.TLabel", background=COLOR_BG, foreground=COLOR_TEXT, font=self.font_title)
        style.configure("H2.TLabel", background=COLOR_BG, foreground=COLOR_TEXT, font=self.font_h2)
        style.configure("Status.TLabel", background=COLOR_BG, foreground=COLOR_MUTED)

        # --- cards (LabelFrames become white panels with a soft border) ---
        style.configure(
            "TLabelframe",
            background=COLOR_CARD,
            bordercolor=COLOR_CARD_BORDER,
            relief="solid",
            borderwidth=1,
        )
        style.configure("TLabelframe.Label", background=COLOR_CARD, foreground=COLOR_TEXT, font=self.font_h2)

        # --- entries / combos: white field, subtle border ---
        style.configure("TEntry", fieldbackground=COLOR_ENTRY_BG, foreground=COLOR_TEXT, bordercolor=COLOR_CARD_BORDER, lightcolor=COLOR_CARD_BORDER, darkcolor=COLOR_CARD_BORDER)
        style.map("TEntry", bordercolor=[("focus", COLOR_PRIMARY)])
        style.configure("TCombobox", fieldbackground=COLOR_ENTRY_BG, background=COLOR_CARD, foreground=COLOR_TEXT, bordercolor=COLOR_CARD_BORDER, arrowcolor=COLOR_PRIMARY)
        style.map("TCombobox", fieldbackground=[("readonly", COLOR_ENTRY_BG)], bordercolor=[("focus", COLOR_PRIMARY)])

        # --- buttons: solid primary, with hover; default neutral ---
        style.configure("TButton", background=COLOR_CARD, foreground=COLOR_TEXT, bordercolor=COLOR_CARD_BORDER, focusthickness=0, padding=(10, 5))
        style.map("TButton", background=[("active", "#eef2f7"), ("disabled", "#e9ebef")], foreground=[("disabled", "#9aa1ab")])
        style.configure("Accent.TButton", background=COLOR_PRIMARY, foreground="#ffffff", bordercolor=COLOR_PRIMARY, font=(self.font_body[0], self.font_body[1], "bold"), padding=(12, 6))
        style.map("Accent.TButton", background=[("active", COLOR_PRIMARY_HOVER), ("disabled", "#9bb8f0")], foreground=[("disabled", "#eef2ff")])
        style.configure("Danger.TButton", background=COLOR_ERR, foreground="#ffffff", bordercolor=COLOR_ERR, padding=(10, 5))
        style.map("Danger.TButton", background=[("active", "#b91c1c")])

        # --- notebook tabs: clean underline-style active tab ---
        style.configure("TNotebook", background=COLOR_BG, borderwidth=0, tabmargins=(8, 6, 8, 0))
        style.configure("TNotebook.Tab", background=COLOR_BG, foreground=COLOR_MUTED, padding=(14, 8), font=self.font_body)
        style.map(
            "TNotebook.Tab",
            background=[("selected", COLOR_CARD), ("active", "#eef2f7")],
            foreground=[("selected", COLOR_PRIMARY), ("active", COLOR_TEXT)],
        )

        # --- checkbuttons / radiobuttons: match background ---
        style.configure("TCheckbutton", background=COLOR_BG, foreground=COLOR_TEXT)
        style.map("TCheckbutton", background=[("active", COLOR_BG)])
        style.configure("TRadiobutton", background=COLOR_BG, foreground=COLOR_TEXT)
        style.map("TRadiobutton", background=[("active", COLOR_BG)])

        # --- scrollbars: thin, neutral ---
        style.configure("Vertical.TScrollbar", background=COLOR_BG, troughcolor=COLOR_BG, bordercolor=COLOR_BG, arrowcolor=COLOR_MUTED)
        style.configure("Horizontal.TScrollbar", background=COLOR_BG, troughcolor=COLOR_BG, bordercolor=COLOR_BG, arrowcolor=COLOR_MUTED)

    def _scrollable_frame(self, parent: ttk.Frame, padding: int = 12) -> ttk.Frame:
        """Wrap a tab's content in a scrollable canvas.

        Tab content can be taller than the visible area at high DPI (e.g. the
        行为/隐私 tab stacks several cards). Without scrolling the bottom rows
        — and even the root status bar — get pushed off-screen. This puts the
        real content frame inside a Canvas with a vertical scrollbar, and keeps
        the inner frame's width tracking the canvas so wrapping stays correct.
        """
        container = ttk.Frame(parent)
        container.pack(fill="both", expand=True)

        canvas = tk.Canvas(
            container,
            background=COLOR_BG,
            borderwidth=0,
            highlightthickness=0,
        )
        vsb = ttk.Scrollbar(container, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=vsb.set)

        vsb.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)

        inner = ttk.Frame(canvas, padding=padding)
        window_id = canvas.create_window((0, 0), window=inner, anchor="nw")

        # Keep the inner frame as wide as the canvas (no horizontal scroll needed).
        def _on_canvas_configure(event):
            canvas.itemconfigure(window_id, width=event.width)

        # Update scrollregion when inner content changes size.
        def _on_inner_configure(event):
            canvas.configure(scrollregion=canvas.bbox("all"))

        canvas.bind("<Configure>", _on_canvas_configure)
        inner.bind("<Configure>", _on_inner_configure)

        # Mouse-wheel scrolling (Windows: delta; binds to canvas + children).
        def _on_wheel(event):
            # Respond only when content actually overflows.
            if canvas.yview() == (0.0, 1.0):
                return
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        def _bind_wheel(widget):
            widget.bind("<MouseWheel>", _on_wheel)
            for child in widget.winfo_children():
                _bind_wheel(child)

        # Bind after children are realized.
        canvas.after(100, lambda: _bind_wheel(canvas))
        inner.bind("<Map>", lambda _e: _bind_wheel(inner))

        return inner

    def _build_notebook(self):
        self.nb = ttk.Notebook(self.root)
        self.nb.pack(fill="both", expand=True, padx=8, pady=8)

        self.home_tab = ttk.Frame(self.nb)
        self.vision_tab = ttk.Frame(self.nb)
        self.main_tab = ttk.Frame(self.nb)
        self.behavior_tab = ttk.Frame(self.nb)
        self.logs_tab = ttk.Frame(self.nb)

        self.nb.add(self.home_tab, text="首页 / 接入")
        self.nb.add(self.vision_tab, text="视觉模型")
        self.nb.add(self.main_tab, text="主模型")
        self.nb.add(self.behavior_tab, text="行为 / 隐私")
        self.nb.add(self.logs_tab, text="日志 / 成本")

        self._build_home(self.home_tab)
        self._build_vision(self.vision_tab)
        self._build_main(self.main_tab)
        self._build_behavior(self.behavior_tab)
        self._build_logs(self.logs_tab)

    # ==================================================================
    # HOME / ACCESS
    # ==================================================================
    def _build_home(self, parent):
        f = self._scrollable_frame(parent)

        ttk.Label(f, text="Agent Eyes", style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            f,
            text="本地 AI 视觉网关。它运行在你自己的电脑上，对外模拟一个 OpenAI-compatible 模型。",
            style="Muted.TLabel",
            wraplength=int(680 * self._font_scale),
        ).pack(anchor="w", pady=(0, 12))

        # Gateway control
        ctrl = ttk.LabelFrame(f, text="本地网关", padding=10)
        ctrl.pack(fill="x", pady=4)
        self.gw_status_var = tk.StringVar(value="未运行")
        ttk.Label(ctrl, text="状态:").grid(row=0, column=0, sticky="w", padx=4, pady=4)
        self.gw_status_label = ttk.Label(ctrl, textvariable=self.gw_status_var, foreground=COLOR_MUTED)
        self.gw_status_label.grid(row=0, column=1, sticky="w", padx=4)
        self.start_btn = ttk.Button(ctrl, text="启动本地网关", command=self.on_start, style="Accent.TButton")
        self.start_btn.grid(row=0, column=2, padx=8)
        self.stop_btn = ttk.Button(ctrl, text="停止网关", command=self.on_stop, state=tk.DISABLED, style="Danger.TButton")
        self.stop_btn.grid(row=0, column=3)

        # Access info
        info = ttk.LabelFrame(f, text="OpenAI-compatible 接入信息", padding=10)
        info.pack(fill="x", pady=8)
        self.base_url_var = tk.StringVar(value=LOCAL_BASE_URL)
        self.api_key_var = tk.StringVar(value=LOCAL_DEFAULT_API_KEY)
        self.model_var = tk.StringVar(value=LOCAL_DEFAULT_MODEL)
        self._labeled_entry(info, "Base URL:", self.base_url_var, 0, copy=True)
        self._labeled_entry(info, "API Key:", self.api_key_var, 1, copy=True)
        self._labeled_entry(info, "Model:", self.model_var, 2, copy=True)

        ttk.Button(info, text="一键复制 cc-switch / ZCode 配置", command=self.copy_access_block).grid(
            row=3, column=1, sticky="w", pady=6
        )

        # Current summary
        summ = ttk.LabelFrame(f, text="当前配置概览", padding=10)
        summ.pack(fill="both", expand=True, pady=8)
        self.summary_text = tk.Text(
            summ, height=10, wrap="word", relief="flat",
            background=COLOR_CARD, foreground=COLOR_TEXT,
            borderwidth=0, highlightthickness=1,
            highlightbackground=COLOR_CARD_BORDER, highlightcolor=COLOR_CARD_BORDER,
            font=self.font_body, padx=8, pady=6,
        )
        self.summary_text.pack(fill="both", expand=True)
        self.summary_text.configure(state=tk.DISABLED)

        # Test buttons
        testf = ttk.Frame(f)
        testf.pack(fill="x", pady=4)
        ttk.Button(testf, text="测试视觉模型", command=lambda: self.run_test("vision")).pack(side="left", padx=4)
        ttk.Button(testf, text="测试主模型", command=lambda: self.run_test("main")).pack(side="left", padx=4)
        ttk.Button(testf, text="测试完整图文链路", command=lambda: self.run_test("full")).pack(side="left", padx=4)

    def _labeled_entry(self, parent, label, var, row, copy=False):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=4, pady=3)
        e = ttk.Entry(parent, textvariable=var, width=48)
        e.grid(row=row, column=1, sticky="w", padx=4, pady=3)
        if copy:
            ttk.Button(parent, text="复制", width=6, command=lambda v=var: self.copy(v.get())).grid(
                row=row, column=2, padx=4
            )

    # ==================================================================
    # VISION PROVIDER + LEVEL
    # ==================================================================
    def _build_vision(self, parent):
        f = self._scrollable_frame(parent)
        ttk.Label(f, text="视觉模型 Provider", style="H2.TLabel").pack(anchor="w")
        ttk.Label(
            f,
            text="视觉模型只生成视觉上下文，不回答用户问题。",
            style="Muted.TLabel",
        ).pack(anchor="w", pady=(0, 10))

        form = ttk.Frame(f)
        form.pack(fill="x")
        self.v_provider = tk.StringVar()
        self.v_key = tk.StringVar()
        self.v_base = tk.StringVar()
        self.v_model = tk.StringVar()
        self.v_net = tk.StringVar()
        self.v_proxy = tk.StringVar()

        self._combo(form, "Provider:", self.v_provider, ["minimax", "custom"], 0)
        self._entry(form, "API Key:", self.v_key, 1, show="*")
        self._show_key_btn(form, self.v_key, 1)
        self._entry(form, "Base URL:", self.v_base, 2)
        self._entry(form, "Model Name:", self.v_model, 3)
        self._combo(form, "网络模式:", self.v_net, list(ALL_NET_MODES), 4)
        self._entry(form, "手动代理 (manual 时生效):", self.v_proxy, 5)

        # Vision level — the ONLY user-facing strength control
        lf = ttk.LabelFrame(f, text="视觉识别强度 (强绑定底层 detail / prompt preset / max output)", padding=10)
        lf.pack(fill="x", pady=12)
        self.vision_level = tk.StringVar(value=LEVEL_STANDARD)
        levels = [
            (LEVEL_LOW, "低成本", ui_label(LEVEL_LOW)),
            (LEVEL_STANDARD, "标准 (推荐)", ui_label(LEVEL_STANDARD)),
            (LEVEL_HIGH, "高精度", ui_label(LEVEL_HIGH)),
        ]
        for val, name, desc in levels:
            rb = ttk.Radiobutton(lf, text=name, value=val, variable=self.vision_level, command=self.on_level_change)
            rb.pack(anchor="w")
            ttk.Label(lf, text=desc, style="Muted.TLabel", wraplength=int(640 * self._font_scale)).pack(anchor="w", padx=24)
        self.level_detail_var = tk.StringVar()
        ttk.Label(lf, textvariable=self.level_detail_var, foreground="#135", wraplength=int(640 * self._font_scale)).pack(
            anchor="w", pady=(8, 0)
        )

        ttk.Button(f, text="测试视觉模型", command=lambda: self.run_test("vision")).pack(anchor="w", pady=8)

    def on_level_change(self):
        self.level_detail_var.set("底层绑定: " + describe_level(self.vision_level.get()))
        if self.vision_level.get() == LEVEL_HIGH:
            self.level_detail_var.set(
                self.level_detail_var.get()
                + "\n⚠ 高精度模式更慢、更贵，仅在你确实需要复杂/密集内容分析时使用。"
            )

    # ==================================================================
    # MAIN PROVIDER
    # ==================================================================
    def _build_main(self, parent):
        f = self._scrollable_frame(parent)
        ttk.Label(f, text="主模型 Provider", style="H2.TLabel").pack(anchor="w")
        ttk.Label(
            f,
            text="主模型负责最终分析。Agent Eyes 会尽量透传 reasoning / thinking。",
            style="Muted.TLabel",
        ).pack(anchor="w", pady=(0, 10))

        form = ttk.Frame(f)
        form.pack(fill="x")
        self.m_provider = tk.StringVar()
        self.m_key = tk.StringVar()
        self.m_base = tk.StringVar()
        self.m_model = tk.StringVar()
        self.m_reasoning = tk.BooleanVar(value=True)
        self.m_net = tk.StringVar()
        self.m_proxy = tk.StringVar()

        self._combo(form, "Provider:", self.m_provider, ["deepseek", "glm", "custom"], 0)
        self._entry(form, "API Key:", self.m_key, 1, show="*")
        self._show_key_btn(form, self.m_key, 1)
        self._entry(form, "Base URL:", self.m_base, 2)
        self._entry(form, "Model Name:", self.m_model, 3)
        self._check(form, "启用 thinking / reasoning 透传", self.m_reasoning, 4)
        self._combo(form, "网络模式:", self.m_net, list(ALL_NET_MODES), 5)
        self._entry(form, "手动代理 (manual 时生效):", self.m_proxy, 6)

        ttk.Button(f, text="测试主模型", command=lambda: self.run_test("main")).pack(anchor="w", pady=8)

    # ==================================================================
    # BEHAVIOR / PRIVACY / BUDGET
    # ==================================================================
    def _build_behavior(self, parent):
        f = self._scrollable_frame(parent)

        ttk.Label(f, text="行为与隐私", style="H2.TLabel").pack(anchor="w")
        ttk.Label(
            f,
            text=PrivacyGate_default_summary(),
            style="Muted.TLabel",
            wraplength=int(640 * self._font_scale),
        ).pack(anchor="w", pady=(0, 10))

        bf = ttk.LabelFrame(f, text="进度提示 / 日志模式", padding=10)
        bf.pack(fill="x", pady=4)
        self.progress_mode = tk.StringVar(value=PROGRESS_COMPACT)
        self.log_mode = tk.StringVar(value=LOG_SAFE)
        self._combo(bf, "进度提示 (图文请求):", self.progress_mode, list(ALL_PROGRESS_MODES), 0)
        self._combo(bf, "日志模式:", self.log_mode, list(ALL_LOG_MODES), 1)
        ttk.Label(
            bf,
            text="safe=仅元数据 | debug=+视觉上下文 | full=+完整请求响应 (含敏感信息, 慎用)",
            style="Muted.TLabel",
            wraplength=int(640 * self._font_scale),
        ).grid(row=2, column=0, columnspan=2, sticky="w", pady=(4, 0))

        pf = ttk.LabelFrame(f, text="隐私 (默认全关，最安全)", padding=10)
        pf.pack(fill="x", pady=4)
        self.save_full_prompt = tk.BooleanVar(value=False)
        self.save_images = tk.BooleanVar(value=False)
        self.save_full_response = tk.BooleanVar(value=False)
        self._check(pf, "保存完整 prompt (仅 full 日志)", self.save_full_prompt, 0)
        self._check(pf, "保存图片 (默认不保存)", self.save_images, 1)
        self._check(pf, "保存完整模型响应 (仅 full 日志)", self.save_full_response, 2)

        cf = ttk.LabelFrame(f, text="成本预算 (CNY, 0=不限)", padding=10)
        cf.pack(fill="x", pady=4)
        self.soft_budget = tk.StringVar(value="0")
        self.hard_budget = tk.StringVar(value="0")
        self._entry(cf, "软预算 (接近时提醒):", self.soft_budget, 0)
        self._entry(cf, "硬预算 (超出阻止高精度):", self.hard_budget, 1)

        ef = ttk.LabelFrame(f, text="超时与缓存", padding=10)
        ef.pack(fill="x", pady=4)
        self.vision_timeout = tk.StringVar(value="30")
        self.main_timeout = tk.StringVar(value="120")
        self.cache_enabled = tk.BooleanVar(value=True)
        self._entry(ef, "视觉模型超时 (秒):", self.vision_timeout, 0)
        self._entry(ef, "主模型超时 (秒):", self.main_timeout, 1)
        self._check(ef, "启用视觉结果缓存 (按图片哈希, 不存原图)", self.cache_enabled, 2)

    # ==================================================================
    # LOGS / COST
    # ==================================================================
    def _build_logs(self, parent):
        f = self._scrollable_frame(parent)

        costf = ttk.LabelFrame(f, text="成本", padding=10)
        costf.pack(fill="x", pady=4)
        self.cost_var = tk.StringVar(value="今日: 0 | 累计: 0 CNY")
        ttk.Label(costf, textvariable=self.cost_var, font=("", 11, "bold")).pack(anchor="w")
        ttk.Button(costf, text="刷新", command=self.refresh_cost).pack(side="left", pady=4)
        ttk.Button(costf, text="清空日志", command=self.clear_logs).pack(side="left", padx=4)

        logf = ttk.LabelFrame(f, text="最近调用日志", padding=10)
        logf.pack(fill="both", expand=True, pady=4)
        self.log_text = scrolledtext.ScrolledText(
            logf, height=16, wrap="word", font=self.font_mono,
            background=COLOR_LOG_BG, foreground=COLOR_LOG_FG,
            borderwidth=0, highlightthickness=1,
            highlightbackground=COLOR_CARD_BORDER, highlightcolor=COLOR_CARD_BORDER,
            insertbackground=COLOR_LOG_FG, padx=8, pady=6,
        )
        self.log_text.pack(fill="both", expand=True)
        self.log_text.configure(state=tk.DISABLED)

    # ==================================================================
    # STATUS BAR
    # ==================================================================
    def _build_status_bar(self):
        bar = ttk.Frame(self.root, relief="sunken", padding=(8, 4))
        bar.pack(side="bottom", fill="x")
        self.save_btn = ttk.Button(bar, text="保存配置", command=self.on_save, style="Accent.TButton")
        self.save_btn.pack(side="left")
        ttk.Button(bar, text="重置为已保存", command=self._refresh_from_settings).pack(side="left", padx=4)
        self.status_var = tk.StringVar(value="就绪")
        ttk.Label(bar, textvariable=self.status_var).pack(side="right")

    # ==================================================================
    # Form helpers
    # ==================================================================
    def _entry(self, parent, label, var, row, show=None):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=4, pady=4)
        e = ttk.Entry(parent, textvariable=var, width=46, show=show)
        e.grid(row=row, column=1, sticky="w", padx=4, pady=4)
        return e

    def _combo(self, parent, label, var, values, row):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=4, pady=4)
        c = ttk.Combobox(parent, textvariable=var, values=values, width=30, state="readonly")
        c.grid(row=row, column=1, sticky="w", padx=4, pady=4)
        return c

    def _check(self, parent, label, var, row):
        ttk.Checkbutton(parent, text=label, variable=var).grid(
            row=row, column=0, columnspan=2, sticky="w", padx=4, pady=3
        )

    def _show_key_btn(self, parent, var, row):
        def toggle():
            if self._show.get():
                self._show.set(False)
                btn.config(text="显示")
                # Re-find the entry on this row to toggle show. Simpler: rebuild not needed;
                # we keep a single masked label approach via a second entry below.
            else:
                self._show.set(True)
                btn.config(text="隐藏")
            self._apply_key_show(parent, var, row)
        if not hasattr(self, "_show"):
            self._show = tk.BooleanVar(value=False)
        btn = ttk.Button(parent, text="显示", width=6, command=toggle)
        btn.grid(row=row, column=2, padx=4)

    def _apply_key_show(self, parent, var, row):
        # Toggle the show attribute of the entry widget in column 1 of this row.
        for child in parent.winfo_children():
            info = child.grid_info()
            if info.get("row") == str(row) and info.get("column") == "1" and isinstance(child, ttk.Entry):
                child.configure(show="" if self._show.get() else "*")

    # ==================================================================
    # Data binding
    # ==================================================================
    def _refresh_from_settings(self):
        s = self.settings
        self.base_url_var.set(f"http://{s.local_host}:{s.local_port}/v1")
        self.api_key_var.set(s.local_api_key)
        self.model_var.set(s.local_model)

        self.v_provider.set(s.vision.provider)
        self.v_key.set(s.vision.api_key)
        self.v_base.set(s.vision.base_url)
        self.v_model.set(s.vision.model)
        self.v_net.set(s.vision.net_mode)
        self.v_proxy.set(s.vision.manual_proxy)

        self.m_provider.set(s.main.provider)
        self.m_key.set(s.main.api_key)
        self.m_base.set(s.main.base_url)
        self.m_model.set(s.main.model)
        self.m_reasoning.set(s.main.enable_reasoning)
        self.m_net.set(s.main.net_mode)
        self.m_proxy.set(s.main.manual_proxy)

        self.vision_level.set(s.vision_level)
        self.on_level_change()

        self.progress_mode.set(s.progress_mode)
        self.log_mode.set(s.log_mode)
        self.save_full_prompt.set(s.save_full_prompt)
        self.save_images.set(s.save_images)
        self.save_full_response.set(s.save_full_response)
        self.soft_budget.set(str(s.budget.soft_budget))
        self.hard_budget.set(str(s.budget.hard_budget))
        self.vision_timeout.set(str(s.vision_timeout))
        self.main_timeout.set(str(s.main_timeout))
        self.cache_enabled.set(s.cache_enabled)

        self._refresh_summary()
        self.refresh_cost()

    def _refresh_summary(self):
        s = self.settings
        b = get_binding(s.vision_level)
        lines = [
            f"视觉模型: {s.vision.provider} / {s.vision.model}",
            f"主模型:   {s.main.provider} / {s.main.model}",
            f"视觉识别强度: {s.vision_level}  (detail={b.provider_detail}, preset={b.prompt_preset}, max_output={b.max_vision_output})",
            f"进度提示: {s.progress_mode} | 日志模式: {s.log_mode}",
            f"视觉网络: {describe_net_mode(s.vision)}",
            f"主模型网络: {describe_net_mode(s.main)}",
            f"预算: soft={s.budget.soft_budget} hard={s.budget.hard_budget} CNY",
        ]
        self.summary_text.configure(state=tk.NORMAL)
        self.summary_text.delete("1.0", tk.END)
        self.summary_text.insert("1.0", "\n".join(lines))
        self.summary_text.configure(state=tk.DISABLED)

    def _collect_settings(self) -> Settings:
        s = self.settings.clone()
        s.vision.provider = self.v_provider.get()
        s.vision.api_key = self.v_key.get()
        s.vision.base_url = self.v_base.get()
        s.vision.model = self.v_model.get()
        s.vision.net_mode = self.v_net.get()
        s.vision.manual_proxy = self.v_proxy.get()
        s.main.provider = self.m_provider.get()
        s.main.api_key = self.m_key.get()
        s.main.base_url = self.m_base.get()
        s.main.model = self.m_model.get()
        s.main.enable_reasoning = bool(self.m_reasoning.get())
        s.main.net_mode = self.m_net.get()
        s.main.manual_proxy = self.m_proxy.get()
        s.set_vision_level(self.vision_level.get())
        s.progress_mode = self.progress_mode.get()
        s.log_mode = self.log_mode.get()
        s.save_full_prompt = bool(self.save_full_prompt.get())
        s.save_images = bool(self.save_images.get())
        s.save_full_response = bool(self.save_full_response.get())
        try:
            s.budget.soft_budget = float(self.soft_budget.get() or 0)
        except ValueError:
            s.budget.soft_budget = 0.0
        try:
            s.budget.hard_budget = float(self.hard_budget.get() or 0)
        except ValueError:
            s.budget.hard_budget = 0.0
        try:
            s.vision_timeout = float(self.vision_timeout.get() or 30)
        except ValueError:
            s.vision_timeout = 30.0
        try:
            s.main_timeout = float(self.main_timeout.get() or 120)
        except ValueError:
            s.main_timeout = 120.0
        s.cache_enabled = bool(self.cache_enabled.get())
        return s

    # ==================================================================
    # Actions
    # ==================================================================
    def on_save(self):
        new = self._collect_settings()
        # Warn when enabling full log mode (spec 14).
        if new.log_mode == LOG_FULL:
            if not messagebox.askyesno(
                "确认开启 full 日志",
                "full 日志模式会记录完整请求和响应（含敏感信息）。仅建议用于兼容性排查，且应在排查后关闭。\n\n确认开启？",
            ):
                return
        commit_settings(new)
        self.settings = new
        # Gateway context must rebuild to pick up new settings.
        try:
            from ..gateway.openai_gateway import reset_context
            reset_context()
        except Exception:
            pass
        self._refresh_summary()
        self.set_status("配置已保存。")

    # ------------------------------------------------------------------
    # Gateway state machine (spec section 4.3): stopped|starting|running|stopping|failed
    # ------------------------------------------------------------------
    def _set_gateway_state(self, state: str, host: str | None = None, port: int | None = None, msg: str = ""):
        self._gateway_state = state
        labels = {
            "stopped": "未启动",
            "starting": "启动中…",
            "running": f"运行中 (http://{host or '127.0.0.1'}:{port or 8866}/v1)",
            "stopping": "停止中…",
            "failed": "启动失败",
        }
        self.gw_status_var.set(labels.get(state, state))
        # Color the status text by state for instant readability.
        status_color = {
            "running": COLOR_OK,
            "failed": COLOR_ERR,
            "starting": COLOR_PRIMARY,
            "stopping": COLOR_WARN,
            "stopped": COLOR_MUTED,
        }.get(state, COLOR_MUTED)
        try:
            self.gw_status_label.configure(foreground=status_color)
        except Exception:
            pass
        if state in ("starting", "running", "stopping"):
            self.start_btn.config(state=tk.DISABLED)
            self.stop_btn.config(state=tk.NORMAL if state == "running" else tk.DISABLED)
        elif state == "stopped":
            self.start_btn.config(state=tk.NORMAL)
            self.stop_btn.config(state=tk.DISABLED)
        elif state == "failed":
            self.start_btn.config(state=tk.NORMAL)
            self.stop_btn.config(state=tk.DISABLED)
        if msg:
            self.set_status(msg)

    @staticmethod
    def _port_in_use(host: str, port: int) -> bool:
        """Cheap pre-check: is something already listening on host:port?"""
        import socket

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.5)
            return s.connect_ex((host, port)) == 0

    @staticmethod
    def _health_check(host: str, port: int, timeout: float = 2.0) -> tuple[bool, str]:
        """Hit GET /v1/health. Returns (ok, detail)."""
        import httpx

        url = f"http://{host}:{port}/v1/health"
        try:
            with httpx.Client(timeout=timeout, trust_env=False) as c:
                r = c.get(url)
            if r.status_code == 200:
                return True, r.json().get("model", "")
            return False, f"HTTP {r.status_code}"
        except Exception as exc:  # noqa: BLE001
            return False, f"{type(exc).__name__}"

    def on_start(self):
        if self._gateway_state in ("starting", "running", "stopping"):
            return  # spec 4.6: do not double-start
        # Persist current form values before starting so the gateway uses them.
        self.on_save()
        s = self._collect_settings()
        host = s.local_host
        port = s.local_port

        # spec 4.5: clear hint if the port is already in use (don't crash).
        if self._port_in_use(host, port):
            # It might be our own previously-started server that lost state, or a
            # foreign process. Either way, refuse and tell the user clearly.
            self._set_gateway_state(
                "failed",
                host,
                port,
                msg=(
                    f"端口 {port} 已被占用。可能原因：另一个 Agent Eyes 网关已在运行，"
                    f"或其它程序占用了该端口。请在 GUI 改端口，或先停止占用 {port} 的程序。"
                ),
            )
            messagebox.showwarning(
                "端口被占用",
                f"端口 {port} 已被占用，无法启动网关。\n\n"
                "解决方法：\n"
                "1. 确认没有另一个 Agent Eyes 网关在运行。\n"
                "2. 在 GUI 中更换端口后保存再启动。\n"
                "3. 关闭占用该端口的其它程序。",
            )
            return

        import uvicorn
        from ..gateway.openai_gateway import create_app, reset_context, frozen_safe_log_config

        self._set_gateway_state("starting", host, port, msg="正在启动网关…")
        try:
            reset_context()
            app = create_app()
            # Use a frozen-safe log_config: uvicorn's default uses dictConfig
            # callable formatters ('()': 'uvicorn.logging.DefaultFormatter')
            # which raise ValueError under PyInstaller and block the gateway.
            config = uvicorn.Config(
                app, host=host, port=port, log_level="warning",
                log_config=frozen_safe_log_config(),
            )
            server = uvicorn.Server(config)
            # Prevent uvicorn from swallowing our window-close / Ctrl-C handling.
            server.config.load()
            self._server = server
            self._server_stop = server.shutdown
        except Exception as exc:  # noqa: BLE001
            self._set_gateway_state("failed", host, port, msg=f"启动失败: {type(exc).__name__}: {exc}")
            return

        self._serve_error = None  # last error from the uvicorn thread, if any

        def _serve():
            try:
                server.run()
            except Exception as exc:  # noqa: BLE001
                # Capture so _verify_started can show the real cause instead of
                # a generic "health check failed".
                self._serve_error = f"{type(exc).__name__}: {exc}"

        self._server_thread = threading.Thread(target=_serve, daemon=True)
        self._server_thread.start()

        # spec 4.7 / 5.3: verify via health check that it actually came up.
        self.root.after(600, lambda: self._verify_started(host, port))

    def _verify_started(self, host: str, port: int):
        if self._gateway_state != "starting":
            return  # user already stopped / closed
        # Poll a few times since the server may need a moment to bind.
        def poll(attempt: int):
            if self._gateway_state != "starting":
                return
            ok, detail = self._health_check(host, port, timeout=1.5)
            if ok:
                self._set_gateway_state("running", host, port, msg=f"网关已启动。模型: {detail}")
                return
            # If the uvicorn thread already crashed, surface its real error.
            if self._serve_error:
                self._set_gateway_state(
                    "failed", host, port, msg=f"网关启动失败: {self._serve_error}"
                )
                return
            if attempt < 6:
                self.root.after(500, lambda: poll(attempt + 1))
            else:
                self._set_gateway_state(
                    "failed", host, port, msg=f"网关启动后健康检查失败 ({detail})。"
                )

        poll(0)

    def on_stop(self):
        if self._gateway_state not in ("running", "starting", "failed"):
            return
        host = self.settings.local_host
        port = self.settings.local_port
        self._set_gateway_state("stopping", host, port, msg="正在停止网关…")

        # Signal the uvicorn server (running in its own thread) to exit. These
        # are plain attribute writes; uvicorn's main loop checks should_exit.
        # We avoid calling the async server.shutdown() coroutine directly and
        # we avoid touching tk from a worker thread.
        if self._server is not None:
            try:
                self._server.should_exit = True
                self._server.force_exit = True
            except Exception:
                pass

        # spec 5.4: confirm the health endpoint is no longer reachable.
        # on_stop runs on the main thread (button callback), so root.after is safe.
        self.root.after(400, lambda: self._verify_stopped(host, port))

    def _verify_stopped(self, host: str, port: int):
        ok, _ = self._health_check(host, port, timeout=1.0)
        if ok and self._gateway_state == "stopping":
            # Still up; retry a couple more times (graceful shutdown can take a beat).
            self.root.after(400, lambda: self._verify_stopped(host, port))
            return
        self._server = None
        self._server_stop = None
        self._set_gateway_state("stopped", msg="网关已停止。")

    def run_test(self, target: str):
        self.set_status(f"正在测试 {target} ...")
        # Run in a worker thread so the UI doesn't freeze.
        def work():
            from ..cli.commands import _test_vision, _test_main, _test_local_gateway

            s = self._collect_settings()
            results = []
            if target in ("vision", "full"):
                results.append(("vision", _test_vision(s)))
            if target in ("main", "full"):
                results.append(("main", _test_main(s)))
            if target == "full":
                results.append(("gateway", _test_local_gateway(s)))
            self.root.after(0, lambda: self._show_test_result(target, results))
        threading.Thread(target=work, daemon=True).start()

    def _show_test_result(self, target, results):
        all_ok = all(r for _, r in results)
        names = {"vision": "视觉模型", "main": "主模型", "gateway": "本地网关"}
        detail = "  ".join(f"{names.get(k,k)}: {'✓' if v else '✗'}" for k, v in results)
        self.set_status(f"测试完成: {detail}")
        if all_ok:
            messagebox.showinfo("测试结果", f"通过 ✓\n\n{detail}\n\n详情见控制台输出。")
        else:
            messagebox.showwarning("测试结果", f"存在失败 ✗\n\n{detail}\n\n详情见控制台输出与上方提示。")

    def refresh_cost(self):
        s = self._collect_settings()
        try:
            from ..core.router import build_context

            ctx = build_context(s)
            today = ctx.cost.today_cost()
            cum = ctx.cost.cumulative_cost()
            self.cost_var.set(f"今日: {today:.6f} | 累计: {cum:.6f} CNY")
            self._refresh_log_view(ctx)
        except Exception as exc:
            self.cost_var.set(f"成本读取失败: {type(exc).__name__}")

    def _refresh_log_view(self, ctx):
        entries = ctx.logger.read_recent(limit=80)
        self.log_text.configure(state=tk.NORMAL)
        self.log_text.delete("1.0", tk.END)
        if not entries:
            self.log_text.insert(tk.END, "(暂无日志)\n")
        for e in entries:
            role = e.get("role", "?")
            ok = "✓" if e.get("success") else "✗"
            ts = e.get("timestamp", "")
            cost = e.get("cost_cny", 0)
            pt = e.get("prompt_tokens", 0)
            ct = e.get("completion_tokens", 0)
            err = e.get("error_kind", "")
            line = f"{ts} [{role}] {ok} in={pt} out={ct} cost={cost}"
            if err:
                line += f" err={err}"
            self.log_text.insert(tk.END, line + "\n")
        self.log_text.see(tk.END)
        self.log_text.configure(state=tk.DISABLED)

    def clear_logs(self):
        if not messagebox.askyesno("确认", "确认清空所有调用日志？此操作不可撤销。"):
            return
        from ..logs.usage_logger import UsageLogger

        UsageLogger(self.settings).clear()
        self.set_status("日志已清空。")
        self.refresh_cost()

    def copy(self, text: str):
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self.set_status("已复制。")

    def copy_access_block(self):
        s = self._collect_settings()
        block = (
            "# Agent Eyes 接入信息 (填入 cc-switch / ZCode / Cherry Studio / OpenWebUI 等)\n"
            f"Base URL: http://{s.local_host}:{s.local_port}/v1\n"
            f"API Key: {s.local_api_key}\n"
            f"Model: {s.local_model}\n"
        )
        self.copy(block)
        messagebox.showinfo("已复制", "接入信息已复制到剪贴板，可粘贴到客户端。")

    def set_status(self, msg: str):
        self.status_var.set(msg)

    def on_close(self):
        """Window close handler (spec 4.7 / 4.8).

        If the gateway is running, ask the user what to do. V1.0's safe default
        is to stop the gateway that the GUI started (we can't easily detach a
        background thread into a self-contained child process yet), but we tell
        the user this explicitly.
        """
        if self._gateway_state in ("running", "starting", "stopping"):
            choice = messagebox.askyesnocancel(
                "网关仍在运行",
                "Agent Eyes 本地网关仍在运行。\n\n"
                "V1.0 说明：关闭 GUI 会停止由 GUI 启动的网关。\n\n"
                "是 = 停止网关并退出\n"
                "否 = 保持网关运行并退出（不推荐，可能残留进程）\n"
                "取消 = 不退出",
            )
            if choice is None:
                return  # cancel
            if choice is True:
                # stop then exit
                self.on_stop()
                # give the server a brief moment to shut down before destroy
                self.root.after(500, self.root.destroy)
                return
            # choice is False: keep running, just close window
            self.root.destroy()
            return
        self.root.destroy()


def PrivacyGate_default_summary() -> str:
    from ..core.privacy import PrivacyGate

    return PrivacyGate.default_summary()


def _enable_dpi_awareness() -> None:
    """Tell Windows this process is per-monitor DPI aware.

    Without this, Windows bitmap-stretches Tk windows on high-DPI displays,
    which is exactly the "blurry" look users see. Must be called BEFORE any
    Tk() is created. Best-effort: no-op on non-Windows or if the API is absent.
    """
    import sys

    if sys.platform != "win32":
        return
    try:
        import ctypes

        # Prefer per-monitor v2 (Win10 1703+), then per-monitor v1, then system.
        for setter in (
            ("shcore", "SetProcessDpiAwareness", 2),  # PROCESS_PER_MONITOR_DPI_AWARE
            ("shcore", "SetProcessDpiAwareness", 1),  # PROCESS_SYSTEM_DPI_AWARE
        ):
            try:
                dll = ctypes.windll[setter[0]]
                getattr(dll, setter[1])(setter[2])
                return
            except Exception:
                continue
        # Fallback: the older SetProcessDPIAware user32 call.
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        # If we can't set it, Tk still works — just may look blurry. Never crash.
        pass


def _system_dpi_scale(root: tk.Misc) -> float:
    """Return the effective UI scale factor (1.0 = 96 DPI)."""
    try:
        import sys

        if sys.platform == "win32":
            import ctypes

            dpi = ctypes.windll.user32.GetDpiForWindow(int(root.winfo_id()))
            if dpi and dpi > 0:
                return dpi / 96.0
            dpi = ctypes.windll.user32.GetDpiForSystem()
            if dpi and dpi > 0:
                return dpi / 96.0
    except Exception:
        pass
    try:
        return float(root.tk.call("tk", "scaling")) / 1.3333  # Tk scaling ~ 96dpi base
    except Exception:
        return 1.0


def launch() -> None:
    """Entry point for `python -m agent_eyes.gui.app` or the gui script."""
    _enable_dpi_awareness()
    root = tk.Tk()
    root.withdraw()  # build off-screen, show once styled + scaled
    app = AgentEyesApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.deiconify()
    root.mainloop()


if __name__ == "__main__":
    launch()
