"""随时语音提问 Claude（配合 Claude 桌面客户端）

在任何窗口里按住热键说话，松开后：
  本地 Whisper 转文字 -> 自动切到 Claude 桌面版 -> （可选）开新对话 -> 粘贴并发送。
用的是你自己的 Claude 订阅，不需要 API key。

运行后在任务栏右下角有一个托盘图标：
  灰色 = 等待中，红色 = 正在录音，橙色 = 正在识别，蓝色 = 正在发送。
右键图标可以切换设置、设置开机自启、退出。

唤醒词（默认开启）：说 “Hey Claude”，听到提示音后说问题，说完停顿一下就自动发送。

热键（默认，可在 config.toml 或托盘菜单修改）：
  右 Ctrl   按住说话，松开发送；或轻按一次开始、再按一次结束
  Esc       录音中按下取消这次录音
"""

from __future__ import annotations

import os
import queue
import re
import shutil
import sys
import threading
import time
import tomllib
from pathlib import Path

# 关掉 huggingface 下载模型时在 Windows 上的 symlink 提示和未登录提示
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")

HERE = Path(__file__).resolve().parent
CONFIG_PATH = HERE / "config.toml"
EXAMPLE_CONFIG_PATH = HERE / "config.example.toml"
LOG_PATH = HERE / "claude-voice.log"
SAMPLE_RATE = 16000
IS_WIN = sys.platform == "win32"
APP_NAME = "Claude 语音提问"


def setup_output():
    """用 pythonw 后台运行时没有控制台，把输出写到日志文件。"""
    if sys.stdout is None or sys.stderr is None:
        if LOG_PATH.exists() and LOG_PATH.stat().st_size > 1_000_000:
            LOG_PATH.unlink()
        log = open(LOG_PATH, "a", encoding="utf-8", buffering=1)
        sys.stdout = sys.stderr = log
        print(f"\n===== 启动 {time.strftime('%Y-%m-%d %H:%M:%S')} =====")
        return True
    if IS_WIN:
        sys.stdout.reconfigure(encoding="utf-8")
    return False


BACKGROUND = setup_output()

import numpy as np  # noqa: E402
import pyperclip  # noqa: E402
import sounddevice as sd  # noqa: E402
from pynput import keyboard  # noqa: E402

from audio import list_input_devices, normalize, resolve_device  # noqa: E402

DEFAULT_CONFIG = {
    "hotkey": "ctrl_r",
    "cancel_key": "esc",
    "hold_threshold": 0.35,
    "target": "claude",          # claude：发到 Claude 桌面版；active：输入到当前窗口
    "auto_send": True,
    "new_chat": True,            # 每次提问前先开一个新对话
    "new_chat_keys": ["ctrl+1", "ctrl+n"],  # 先切到“对话”页，再新建对话
    "new_chat_wait": 1.0,
    "click_composer": False,
    "composer_position": [0.5, 0.9],
    "claude_path": "",
    "whisper_model": "small",
    "whisper_device": "auto",
    "language": "",
    "initial_prompt": "以下是普通话的句子，使用简体中文和标点。",
    "input_device": "",          # 空 = 系统默认麦克风；也可以填编号或名字的一部分
    "auto_gain": True,           # 麦克风声音太小时自动放大
    "max_gain": 200,
    "wake_word": True,           # 说唤醒词开始提问
    "wake_words": ["HEY CLAUDE"],
    "wake_threshold": 0.15,      # 越小越容易唤醒（也越容易误触发）
    "wake_variants": True,       # 同时接受常见读法，比如 Hey Cloud、嘿克劳德
    "wake_verify": True,         # 拿不准时用语音识别再确认一次
    "wake_vad": True,            # 短短一句话时也用语音识别听一遍
    "wake_score": 1.0,
    "wake_silence": 1.0,         # 唤醒后停顿多少秒算说完
    "wake_no_speech_timeout": 6.0,
    "wake_max_seconds": 30,
    "wake_noise_ratio": 3.0,
    "wake_min_level": 0.01,
}


# ---------------------------------------------------------------- 设置文件
def merge_new_settings():
    """升级后，把 config.example.toml 里新增的设置项补进用户的 config.toml（不改已有的）。"""
    ex_text = EXAMPLE_CONFIG_PATH.read_text(encoding="utf-8")
    user_text = CONFIG_PATH.read_text(encoding="utf-8")
    user = tomllib.loads(user_text)
    missing = [k for k in tomllib.loads(ex_text) if k not in user]
    if not missing:
        return
    lines = []
    for k in missing:
        if m := re.search(rf"^{re.escape(k)}\s*=.*$", ex_text, re.M):
            lines.append(m.group(0))
    CONFIG_PATH.write_text(
        user_text.rstrip("\n") + "\n\n# —— 新版本新增的设置（自动补上，可以修改）——\n" + "\n".join(lines) + "\n",
        encoding="utf-8",
    )
    print(f"已把新设置项补进 config.toml：{', '.join(missing)}")


def load_config() -> dict:
    if not CONFIG_PATH.exists() and EXAMPLE_CONFIG_PATH.exists():
        shutil.copy(EXAMPLE_CONFIG_PATH, CONFIG_PATH)
    elif CONFIG_PATH.exists() and EXAMPLE_CONFIG_PATH.exists():
        try:
            merge_new_settings()
        except Exception as e:
            print(f"补充新设置项失败：{e}")
    cfg = dict(DEFAULT_CONFIG)
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH, "rb") as f:
            cfg.update(tomllib.load(f))
    # 兼容旧版设置
    if cfg.get("new_chat_shortcut"):
        cfg["new_chat"] = True
        cfg["new_chat_keys"] = [cfg["new_chat_shortcut"]]
    return cfg


def _toml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return str(v)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    return '"' + str(v).replace("\\", "\\\\").replace('"', '\\"') + '"'


def save_config_value(key: str, value):
    """改写 config.toml 里的一行（保留其他内容和注释）。"""
    line = f"{key} = {_toml_value(value)}"
    text = CONFIG_PATH.read_text(encoding="utf-8") if CONFIG_PATH.exists() else ""
    pattern = re.compile(rf"^{re.escape(key)}\s*=.*?(\s+#.*)?$", re.M)
    m = pattern.search(text)
    if m:
        text = text[: m.start()] + line + (m.group(1) or "") + text[m.end():]
    else:
        text = text.rstrip("\n") + "\n" + line + "\n"
    CONFIG_PATH.write_text(text, encoding="utf-8")


def parse_key(name: str):
    name = name.strip().lower()
    if hasattr(keyboard.Key, name):
        return getattr(keyboard.Key, name)
    if len(name) == 1:
        return keyboard.KeyCode.from_char(name)
    raise ValueError(f"无法识别的按键名：{name}（例：ctrl_r, alt_r, f8, caps_lock）")


# ---------------------------------------------------------------- 提示音
def _tone(freqs, dur=0.07, vol=0.25):
    parts = []
    for fr in freqs:
        t = np.arange(int(SAMPLE_RATE * dur)) / SAMPLE_RATE
        env = np.minimum(1, np.minimum(t, dur - t) * 80)
        parts.append(vol * env * np.sin(2 * np.pi * fr * t))
    return np.concatenate(parts).astype(np.float32)


BEEP_START = _tone([660, 990])
BEEP_STOP = _tone([990, 660])
BEEP_CANCEL = _tone([400, 300])


def beep(sound):
    try:
        sd.play(sound, SAMPLE_RATE)
    except Exception:
        pass


# ---------------------------------------------------------------- 录音
class Recorder:
    def __init__(self, cfg):
        self.cfg = cfg
        self.frames: list[np.ndarray] = []
        self.stream: sd.InputStream | None = None

    def start(self):
        self.frames = []
        self.stream = sd.InputStream(
            samplerate=SAMPLE_RATE, channels=1, dtype="float32",
            device=resolve_device(self.cfg.get("input_device")),
            callback=lambda data, *_: self.frames.append(data.copy()),
        )
        self.stream.start()

    def stop(self) -> np.ndarray:
        if self.stream:
            self.stream.stop()
            self.stream.close()
            self.stream = None
        if not self.frames:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(self.frames)[:, 0]


# ---------------------------------------------------------------- 语音转文字
def _is_gpu_error(e: Exception) -> bool:
    msg = str(e).lower()
    return any(k in msg for k in ("cublas", "cudnn", "cuda", "cudart", ".dll"))


class Transcriber:
    def __init__(self, cfg):
        self.cfg = cfg
        self.lock = threading.Lock()  # 问题识别和唤醒词二次确认可能同时调用
        self.language = cfg["language"] or None
        self.initial_prompt = cfg["initial_prompt"] or None
        device = cfg["whisper_device"]
        if device == "auto":
            try:
                import ctranslate2
                device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
            except Exception:
                device = "cpu"
        self._load(device)
        if self.device == "cuda":
            # 有显卡但没装 CUDA 运行库时，要到真正计算才会报错，所以先试算一次
            try:
                list(self.model.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32), vad_filter=False)[0])
            except Exception as e:
                if not _is_gpu_error(e):
                    raise
                print("显卡加速不可用（缺少 CUDA 运行库），改用 CPU。")
                self._load("cpu")

    def _load(self, device: str):
        from faster_whisper import WhisperModel

        compute = "float16" if device == "cuda" else "int8"
        name = self.cfg["whisper_model"]
        print(f"加载语音识别模型 {name}（{device}）…")
        try:  # 已经下载过就直接用本地文件，启动更快，也不用联网
            self.model = WhisperModel(name, device=device, compute_type=compute, local_files_only=True)
        except Exception:
            print("首次使用，正在下载模型，请稍等…")
            self.model = WhisperModel(name, device=device, compute_type=compute)
        self.device = device

    def _run(self, audio: np.ndarray) -> str:
        segments, _ = self.model.transcribe(
            audio, language=self.language, beam_size=5,
            vad_filter=True, initial_prompt=self.initial_prompt,
        )
        return "".join(s.text for s in segments).strip()

    def __call__(self, audio: np.ndarray) -> str:
        with self.lock:
            try:
                return self._run(audio)
            except Exception as e:
                if self.device != "cuda" or not _is_gpu_error(e):
                    raise
                print("显卡加速出错，改用 CPU 重新识别…")
                self._load("cpu")
                return self._run(audio)

    def verify_wake(self, audio: np.ndarray, words: list[str]) -> tuple[bool, str]:
        """唤醒词二次确认：听一下这 2 秒里是不是说了唤醒词。"""
        from wakeword import wake_text_match

        with self.lock:
            segments, _ = self.model.transcribe(
                normalize(audio), language="en", beam_size=1, vad_filter=False,
                condition_on_previous_text=False, without_timestamps=True,
            )
            text = "".join(s.text for s in segments).strip()
        return wake_text_match(text, words), text


# ---------------------------------------------------------------- 找到并激活 Claude 窗口（Windows）
class ClaudeWindow:
    def __init__(self, cfg):
        self.cfg = cfg

    def find(self):
        import psutil
        import win32gui
        import win32process

        found = []

        def cb(hwnd, _):
            if not win32gui.IsWindowVisible(hwnd) or not win32gui.GetWindowText(hwnd):
                return
            try:
                _, pid = win32process.GetWindowThreadProcessId(hwnd)
                if psutil.Process(pid).name().lower() != "claude.exe":
                    return
            except Exception:
                return
            l, t, r, b = win32gui.GetWindowRect(hwnd)
            found.append(((r - l) * (b - t), hwnd))

        win32gui.EnumWindows(cb, None)
        return max(found)[1] if found else None

    def launch(self):
        path = self.cfg["claude_path"] or os.path.expandvars(r"%LOCALAPPDATA%\AnthropicClaude\claude.exe")
        print("Claude 窗口没打开，正在打开…")
        if Path(path).exists():
            os.startfile(path)
        else:
            os.startfile("claude://")  # 交给系统按协议打开（商店版也能用）
        for _ in range(40):
            time.sleep(0.5)
            if hwnd := self.find():
                time.sleep(2.5)  # 等界面加载完
                return hwnd
        raise RuntimeError("找不到 Claude 桌面版窗口。请先手动打开 Claude，或在 config.toml 里填写 claude_path。")

    def activate(self) -> tuple[int, int, int, int]:
        import win32api
        import win32con
        import win32gui
        import win32process

        hwnd = self.find() or self.launch()
        if win32gui.IsIconic(hwnd):
            win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
        # Windows 限制后台程序抢焦点，借用当前前台窗口的输入线程绕过
        fg = win32gui.GetForegroundWindow()
        fg_thread = win32process.GetWindowThreadProcessId(fg)[0] if fg else 0
        me = win32api.GetCurrentThreadId()
        attached = False
        try:
            if fg_thread and fg_thread != me:
                win32process.AttachThreadInput(me, fg_thread, True)
                attached = True
            win32gui.BringWindowToTop(hwnd)
            win32gui.SetForegroundWindow(hwnd)
        except Exception:
            pass
        finally:
            if attached:
                win32process.AttachThreadInput(me, fg_thread, False)
        if win32gui.GetForegroundWindow() != hwnd:
            # 备用办法：模拟一次 Alt 键后再切换
            kb = keyboard.Controller()
            kb.press(keyboard.Key.alt)
            kb.release(keyboard.Key.alt)
            win32gui.SetForegroundWindow(hwnd)
        time.sleep(0.35)
        return win32gui.GetWindowRect(hwnd)


# ---------------------------------------------------------------- 输出到窗口
class Typer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.kb = keyboard.Controller()
        self.claude = ClaudeWindow(cfg)

    @property
    def to_claude(self) -> bool:
        return self.cfg["target"] == "claude" and IS_WIN

    def combo(self, spec: str):
        keys = [parse_key(k) for k in spec.replace(" ", "").split("+")]
        for k in keys:
            self.kb.press(k)
        for k in reversed(keys):
            self.kb.release(k)

    def send(self, text: str):
        if self.to_claude:
            rect = self.claude.activate()
            if self.cfg["new_chat"]:
                for spec in self.cfg["new_chat_keys"]:
                    self.combo(spec)
                    time.sleep(0.3)
                time.sleep(self.cfg["new_chat_wait"])  # 等新对话页面出来，输入框会自动获得焦点
            elif self.cfg["click_composer"]:
                from pynput.mouse import Button, Controller
                l, t, r, b = rect
                fx, fy = self.cfg["composer_position"]
                m = Controller()
                old = m.position
                m.position = (int(l + (r - l) * fx), int(t + (b - t) * fy))
                m.click(Button.left)
                m.position = old
                time.sleep(0.15)

        # 用剪贴板粘贴（中文最可靠），之后恢复原来的剪贴板内容
        try:
            old_clip = pyperclip.paste()
        except Exception:
            old_clip = None
        pyperclip.copy(text)
        time.sleep(0.05)
        self.combo("cmd+v" if sys.platform == "darwin" else "ctrl+v")
        time.sleep(0.25)
        if self.cfg["auto_send"]:
            self.kb.press(keyboard.Key.enter)
            self.kb.release(keyboard.Key.enter)
        if old_clip is not None:
            time.sleep(0.3)
            pyperclip.copy(old_clip)


# ---------------------------------------------------------------- 托盘图标
STATES = {
    "loading": ((150, 150, 150), "正在启动…"),
    "idle": ((90, 90, 90), "等待中，按住热键或说唤醒词"),
    "paused": ((190, 190, 190), "热键已暂停"),
    "recording": ((220, 50, 47), "正在录音…"),
    "transcribing": ((230, 140, 20), "正在识别…"),
    "sending": ((40, 110, 220), "正在发送到 Claude…"),
}


def make_icon(rgb):
    from PIL import Image, ImageDraw

    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.ellipse((2, 2, 62, 62), fill=rgb + (255,))
    # 白色麦克风
    d.rounded_rectangle((24, 12, 40, 38), radius=8, fill="white")
    d.arc((17, 22, 47, 46), start=0, end=180, fill="white", width=4)
    d.line((32, 46, 32, 53), fill="white", width=4)
    d.line((24, 53, 40, 53), fill="white", width=4)
    return img


class Tray:
    def __init__(self, app: "App"):
        import pystray
        from pystray import Menu, MenuItem as Item

        self.app = app
        self.images = {k: make_icon(v[0]) for k, v in STATES.items()}
        cfg = app.cfg

        def toggle(key):
            def f(icon, item):
                app.set_option(key, not cfg[key])
            return f

        def checked(key):
            return lambda item: bool(cfg[key])

        def set_target(value):
            return lambda icon, item: app.set_option("target", value)

        def mic_items():
            current = str(cfg.get("input_device") or "")

            def choose(value):
                return lambda icon, item: app.set_microphone(value)

            yield Item("系统默认", choose(""), radio=True, checked=lambda item: current == "")
            try:
                devices = list_input_devices()
            except Exception:
                devices = []
            for _, name in devices:
                yield Item(name, choose(name), radio=True, checked=lambda item, n=name: current == n)

        def autostart_toggle(icon, item):
            import autostart
            try:
                autostart.disable() if autostart.is_enabled() else autostart.enable(start_now=False)
            except Exception as e:
                self.notify(f"设置开机自启失败：{e}")

        def autostart_checked(item):
            try:
                import autostart
                return autostart.is_enabled()
            except Exception:
                return False

        menu = Menu(
            Item(lambda item: "状态：" + STATES[app.state][1], None, enabled=False),
            Menu.SEPARATOR,
            Item("启用热键和唤醒词", lambda icon, item: app.toggle_paused(), checked=lambda item: not app.paused),
            Item(lambda item: "唤醒词：" + " / ".join(w.title() for w in cfg["wake_words"]),
                 lambda icon, item: app.toggle_wake(), checked=checked("wake_word")),
            Item("发送到 Claude 桌面版", set_target("claude"), radio=True,
                 checked=lambda item: cfg["target"] == "claude"),
            Item("输入到当前窗口", set_target("active"), radio=True,
                 checked=lambda item: cfg["target"] == "active"),
            Item("麦克风", Menu(mic_items)),
            Item("每次提问开新对话", toggle("new_chat"), checked=checked("new_chat")),
            Item("自动发送（关掉则只粘贴）", toggle("auto_send"), checked=checked("auto_send")),
            Menu.SEPARATOR,
            Item("开机自动启动", autostart_toggle, checked=autostart_checked, visible=IS_WIN),
            Item("打开设置文件", lambda icon, item: _open(CONFIG_PATH)),
            Item("打开日志", lambda icon, item: _open(LOG_PATH), visible=BACKGROUND),
            Menu.SEPARATOR,
            Item("退出", lambda icon, item: app.quit()),
        )
        self.icon = pystray.Icon("claude-voice", self.images["loading"], APP_NAME, menu)

    def set_state(self, state: str):
        self.icon.icon = self.images[state]
        self.icon.title = f"{APP_NAME}：{STATES[state][1]}"
        try:
            self.icon.update_menu()
        except Exception:
            pass

    def notify(self, msg: str):
        print(msg)
        try:
            self.icon.notify(msg, APP_NAME)
        except Exception:
            pass


def _open(path: Path):
    if not path.exists():
        path.touch()
    if IS_WIN:
        os.startfile(path)


# ---------------------------------------------------------------- 只允许运行一个
def acquire_single_instance():
    if not IS_WIN:
        return True
    import win32api
    import win32event
    import winerror

    global _MUTEX
    _MUTEX = win32event.CreateMutex(None, False, "Local\\claude-voice-hotkey")
    return win32api.GetLastError() != winerror.ERROR_ALREADY_EXISTS


# ---------------------------------------------------------------- 主控制
class App:
    def __init__(self):
        self.cfg = load_config()
        if "--debug" in sys.argv:
            self.cfg["wake_debug"] = True
        self.hotkey = parse_key(self.cfg["hotkey"])
        self.cancel_key = parse_key(self.cfg["cancel_key"])
        self.state = "loading"
        self.paused = False
        self.tray = Tray(self)
        self.typer = Typer(self.cfg)
        self.recorder = Recorder(self.cfg)
        self.transcribe: Transcriber | None = None
        self.recording = False
        self.toggle_mode = False
        self.key_down = False
        self.press_time = 0.0
        self.jobs: queue.Queue[np.ndarray] = queue.Queue()
        self.lock = threading.Lock()
        self.listener: keyboard.Listener | None = None
        self.wake = None

    def set_state(self, state: str):
        self.state = state
        self.tray.set_state(state)

    def idle(self):
        self.set_state("paused" if self.paused else "idle")

    def set_option(self, key, value):
        self.cfg[key] = value
        try:
            save_config_value(key, value)
        except Exception as e:
            self.tray.notify(f"保存设置失败：{e}")
        self.tray.set_state(self.state)

    def toggle_paused(self):
        self.paused = not self.paused
        if self.paused and self.recording:
            self.cancel_recording()
        if self.paused and self.wake and self.wake.recording:
            self.wake.cancel_now()
        if self.state in ("idle", "paused"):
            self.idle()

    # ---- 唤醒词
    def start_wake(self):
        if self.wake and self.wake.is_alive():
            return
        from wakeword import WakeListener

        self.wake = WakeListener(
            self.cfg, on_wake=self.on_wake, on_audio=self.on_wake_audio,
            on_cancel=self.on_wake_cancel, is_busy=self.busy,
            verify=lambda audio: self.transcribe.verify_wake(audio, self.cfg["wake_words"]),
            log=lambda m: print(m),
        )
        self.wake.start()

        def watch(w=self.wake):  # 启动失败时提醒
            w.join()
            if w.error:
                self.tray.notify(f"唤醒词无法使用：{w.error}")
        threading.Thread(target=watch, daemon=True).start()

    def stop_wake(self):
        if self.wake:
            self.wake.stop()
            self.wake = None

    def set_microphone(self, value: str):
        self.set_option("input_device", value)
        if self.wake:  # 唤醒词换用新的麦克风
            self.stop_wake()
            time.sleep(0.6)
            self.start_wake()

    def toggle_wake(self):
        self.set_option("wake_word", not self.cfg["wake_word"])
        if self.transcribe is None:
            return  # 还在加载，加载完会按设置启动
        self.start_wake() if self.cfg["wake_word"] else self.stop_wake()

    def busy(self) -> bool:
        return self.paused or self.recording or self.state in ("loading", "transcribing", "sending")

    def on_wake(self):
        beep(BEEP_START)
        self.set_state("recording")
        print("\n🎙  唤醒了，正在听…", flush=True)

    def on_wake_audio(self, audio):
        beep(BEEP_STOP)
        self.set_state("transcribing")
        self.jobs.put(audio)

    def on_wake_cancel(self):
        beep(BEEP_CANCEL)
        self.idle()

    # ---- 键盘事件（在 pynput 线程中，要尽快返回）
    def on_press(self, key):
        if self.paused:
            return
        if self.transcribe is None:
            if key == self.hotkey and not self.key_down:
                self.key_down = True
                self.tray.notify("语音识别模型还在加载，请稍等几秒")
            return
        wake_rec = self.wake is not None and self.wake.recording
        if key == self.cancel_key:
            if wake_rec:
                self.wake.cancel_now()
                return
            with self.lock:
                if self.recording:
                    self.cancel_recording()
            return
        if key != self.hotkey or self.key_down:
            return  # 忽略按住时的自动重复
        if wake_rec:  # 唤醒后录音中按热键：马上结束并发送
            self.key_down = True
            self.wake.finish_now()
            return
        self.key_down = True
        self.press_time = time.monotonic()
        with self.lock:
            if self.recording:  # 切换模式下第二次按键：结束录音
                self.finish_recording()
            else:
                self.start_recording()

    def on_release(self, key):
        if key != self.hotkey:
            return
        self.key_down = False
        held = time.monotonic() - self.press_time
        with self.lock:
            if not self.recording or self.toggle_mode:
                return
            if held < self.cfg["hold_threshold"]:
                self.toggle_mode = True  # 轻按：继续录，等下一次按键结束
                print("（录音中，说完再按一次热键）")
            else:
                self.finish_recording()

    def start_recording(self):
        beep(BEEP_START)
        time.sleep(0.12)  # 避免把提示音录进去
        try:
            self.recorder.start()
        except Exception as e:
            self.tray.notify(f"无法打开麦克风：{e}")
            return
        self.recording = True
        self.toggle_mode = False
        self.set_state("recording")
        print("\n🎙  正在听…", flush=True)

    def cancel_recording(self):
        self.recorder.stop()
        self.recording = self.toggle_mode = False
        beep(BEEP_CANCEL)
        print("（已取消）")
        self.idle()

    def finish_recording(self):
        audio = self.recorder.stop()
        self.recording = self.toggle_mode = False
        beep(BEEP_STOP)
        if len(audio) < SAMPLE_RATE * 0.4:
            print("（太短，已忽略）")
            self.idle()
            return
        self.set_state("transcribing")
        self.jobs.put(audio)

    # ---- 处理线程
    def worker(self):
        try:
            self.transcribe = Transcriber(self.cfg)
        except Exception as e:
            self.tray.notify(f"语音识别模型加载失败：{e}")
            return
        self.idle()
        if self.cfg["wake_word"]:
            self.start_wake()
        where = "Claude 桌面版" if self.typer.to_claude else "当前窗口"
        print(f"\n准备好了。按住【{self.cfg['hotkey']}】说话，松开后发到{where}；"
              f"轻按一次可持续录音，再按一次结束；录音时按【{self.cfg['cancel_key']}】取消。")
        if not BACKGROUND:
            print("右键任务栏托盘里的麦克风图标可以改设置或退出；在本窗口按 Ctrl+C 也能退出。\n")
        while True:
            audio = self.jobs.get()
            if audio is None:
                return
            try:
                self.set_state("transcribing")
                t0 = time.monotonic()
                if self.cfg["auto_gain"]:
                    audio = normalize(audio)
                text = self.transcribe(audio)
                if not text:
                    self.tray.notify("没听清，请再说一次")
                    continue
                print(f"你：{text}   [识别 {time.monotonic() - t0:.1f}s]")
                # 等热键松开再操作键盘，否则 Ctrl 还按着会变成别的快捷键
                for _ in range(50):
                    if not self.key_down:
                        break
                    time.sleep(0.05)
                self.set_state("sending")
                self.typer.send(text)
            except Exception as e:
                self.tray.notify(f"出错：{e}")
            finally:
                if not self.recording and not (self.wake and self.wake.recording):
                    self.idle()

    def quit(self):
        print("再见！")
        if self.listener:
            self.listener.stop()
        self.stop_wake()
        self.jobs.put(None)
        self.tray.icon.stop()

    def run(self):
        self.listener = keyboard.Listener(on_press=self.on_press, on_release=self.on_release)
        self.listener.start()
        threading.Thread(target=self.worker, daemon=True).start()
        if BACKGROUND:
            self.tray.icon.run()
            return
        # 控制台模式：托盘在后台线程，主线程等 Ctrl+C
        self.tray.icon.run_detached()
        try:
            while self.listener.is_alive():
                self.listener.join(0.5)
        except KeyboardInterrupt:
            self.quit()


if __name__ == "__main__":
    if not acquire_single_instance():
        print("已经有一个在运行了（看看任务栏右下角的麦克风图标）。")
        if not BACKGROUND:
            time.sleep(3)
        sys.exit(0)
    App().run()
