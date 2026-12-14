"""随时语音提问 Claude（配合 Claude 桌面客户端）

在任何窗口里按住热键说话，松开后：
  本地 Whisper 转文字 -> 自动切到 Claude 桌面版 -> 粘贴到输入框 -> 发送。
用的是你自己的 Claude 订阅，不需要 API key。

热键（默认，可在 config.toml 修改）：
  右 Ctrl   按住说话，松开发送；或轻按一次开始、再按一次结束
  Esc       录音中按下取消这次录音
  在本窗口按 Ctrl+C 退出
"""

from __future__ import annotations

import os
import queue
import sys
import threading
import time
import tomllib
from pathlib import Path

# 关掉 huggingface 下载模型时在 Windows 上的 symlink 提示和未登录提示
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")

import numpy as np
import pyperclip
import sounddevice as sd
from pynput import keyboard

HERE = Path(__file__).resolve().parent
SAMPLE_RATE = 16000
IS_WIN = sys.platform == "win32"

DEFAULT_CONFIG = {
    "hotkey": "ctrl_r",
    "cancel_key": "esc",
    "hold_threshold": 0.35,
    "target": "claude",          # claude：发到 Claude 桌面版；active：输入到当前窗口
    "auto_send": True,
    "new_chat_shortcut": "",     # 例如 "ctrl+shift+o"；留空则发到当前对话
    "click_composer": False,
    "composer_position": [0.5, 0.9],
    "claude_path": "",
    "whisper_model": "small",
    "whisper_device": "auto",
    "language": "",
    "initial_prompt": "以下是普通话的句子，使用简体中文和标点。",
}


def load_config() -> dict:
    cfg = dict(DEFAULT_CONFIG)
    path = HERE / "config.toml"
    if path.exists():
        with open(path, "rb") as f:
            cfg.update(tomllib.load(f))
    return cfg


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
    def __init__(self):
        self.frames: list[np.ndarray] = []
        self.stream: sd.InputStream | None = None

    def start(self):
        self.frames = []
        self.stream = sd.InputStream(
            samplerate=SAMPLE_RATE, channels=1, dtype="float32",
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
        try:
            return self._run(audio)
        except Exception as e:
            if self.device != "cuda" or not _is_gpu_error(e):
                raise
            print("显卡加速出错，改用 CPU 重新识别…")
            self._load("cpu")
            return self._run(audio)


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
        print("Claude 没有打开，正在启动…")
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
        self.window = ClaudeWindow(cfg) if cfg["target"] == "claude" and IS_WIN else None
        if cfg["target"] == "claude" and not IS_WIN:
            print("（自动切换到 Claude 窗口目前只支持 Windows，将输入到当前窗口）")

    def combo(self, spec: str):
        keys = [parse_key(k) for k in spec.replace(" ", "").split("+")]
        for k in keys:
            self.kb.press(k)
        for k in reversed(keys):
            self.kb.release(k)

    def send(self, text: str):
        if self.window:
            rect = self.window.activate()
            if self.cfg["new_chat_shortcut"]:
                self.combo(self.cfg["new_chat_shortcut"])
                time.sleep(0.8)
            if self.cfg["click_composer"]:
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


# ---------------------------------------------------------------- 主控制
class App:
    def __init__(self):
        self.cfg = load_config()
        self.hotkey = parse_key(self.cfg["hotkey"])
        self.cancel_key = parse_key(self.cfg["cancel_key"])
        self.transcribe = Transcriber(self.cfg)
        self.typer = Typer(self.cfg)
        self.recorder = Recorder()
        self.recording = False
        self.toggle_mode = False
        self.key_down = False
        self.press_time = 0.0
        self.jobs: queue.Queue[np.ndarray] = queue.Queue()
        self.lock = threading.Lock()

    # ---- 键盘事件（在 pynput 线程中，要尽快返回）
    def on_press(self, key):
        if key == self.cancel_key:
            with self.lock:
                if self.recording:
                    self.recorder.stop()
                    self.recording = self.toggle_mode = False
                    beep(BEEP_CANCEL)
                    print("（已取消）")
            return
        if key != self.hotkey or self.key_down:
            return  # 忽略按住时的自动重复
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
            print(f"[无法打开麦克风：{e}]")
            return
        self.recording = True
        self.toggle_mode = False
        print("\n🎙  正在听…", flush=True)

    def finish_recording(self):
        audio = self.recorder.stop()
        self.recording = self.toggle_mode = False
        beep(BEEP_STOP)
        if len(audio) < SAMPLE_RATE * 0.4:
            print("（太短，已忽略）")
            return
        self.jobs.put(audio)

    # ---- 处理线程
    def worker(self):
        while True:
            audio = self.jobs.get()
            try:
                t0 = time.monotonic()
                text = self.transcribe(audio)
                if not text:
                    print("（没听清，请再说一次）")
                    continue
                print(f"你：{text}   [识别 {time.monotonic() - t0:.1f}s]")
                # 等热键松开再操作键盘，否则 Ctrl 还按着会变成别的快捷键
                for _ in range(50):
                    if not self.key_down:
                        break
                    time.sleep(0.05)
                self.typer.send(text)
            except Exception as e:
                print(f"\n[出错：{e}]")

    def run(self):
        threading.Thread(target=self.worker, daemon=True).start()
        where = "Claude 桌面版" if self.typer.window else "当前窗口"
        print(
            f"\n准备好了。按住【{self.cfg['hotkey']}】说话，松开后会发到{where}；"
            f"轻按一次可持续录音，再按一次结束；录音时按【{self.cfg['cancel_key']}】取消。\n"
            f"在本窗口按 Ctrl+C 退出。\n"
        )
        with keyboard.Listener(on_press=self.on_press, on_release=self.on_release) as listener:
            try:
                while listener.is_alive():
                    listener.join(0.5)
            except KeyboardInterrupt:
                print("再见！")


if __name__ == "__main__":
    if IS_WIN:
        sys.stdout.reconfigure(encoding="utf-8")
    App().run()
