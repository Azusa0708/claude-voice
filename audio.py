"""麦克风相关的小工具：列出/选择麦克风，自动增益。"""

from __future__ import annotations

import collections

import numpy as np
import sounddevice as sd


def list_input_devices() -> list[tuple[int, str]]:
    """系统默认音频接口下所有能录音的设备：[(编号, 名字)]。"""
    try:
        hostapi = sd.default.hostapi
    except Exception:
        hostapi = 0
    out = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0 and d["hostapi"] == hostapi:
            out.append((i, d["name"]))
    return out


def resolve_device(setting) -> int | None:
    """把 config 里的 input_device（空、编号或名字的一部分）换成设备编号；None 表示系统默认。"""
    if setting in (None, "", -1):
        return None
    if isinstance(setting, int) or (isinstance(setting, str) and setting.strip().isdigit()):
        return int(setting)
    name = str(setting).strip().lower()
    for i, n in list_input_devices():
        if name in n.lower():
            return i
    for i, d in enumerate(sd.query_devices()):  # 其他音频接口里再找一次
        if d["max_input_channels"] > 0 and name in d["name"].lower():
            return i
    print(f"找不到名字里有“{setting}”的麦克风，改用系统默认麦克风。")
    return None


def device_name(device: int | None) -> str:
    try:
        return sd.query_devices(device, kind="input")["name"] if device is None else sd.query_devices(device)["name"]
    except Exception:
        return "默认麦克风"


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x * x))) if len(x) else 0.0


class AutoGain:
    """自动增益：根据最近几秒里说话时的音量，把声音放大到正常水平。

    有些耳机麦克风（比如 EarPods）在 Windows 上的录音音量非常小，
    唤醒词检测模型对音量敏感，放大后才能稳定检测。
    """

    def __init__(self, target: float = 0.08, max_gain: float = 200.0, seconds: float = 5.0, chunk_s: float = 0.1):
        self.target = target
        self.max_gain = max(1.0, max_gain)
        self.levels = collections.deque(maxlen=max(1, int(seconds / chunk_s)))
        self.gain = 1.0

    def __call__(self, x: np.ndarray) -> np.ndarray:
        self.levels.append(rms(x))
        ref = max(self.levels)  # 最近几秒里最响的一段，通常是说话
        want = min(self.max_gain, max(1.0, self.target / max(ref, 1e-6)))
        # 变响时马上降低增益，变安静时慢慢升高，避免把短暂的安静也放得很大
        self.gain = want if want < self.gain else self.gain + (want - self.gain) * 0.05
        return np.clip(x * self.gain, -1.0, 1.0).astype(np.float32)


def normalize(audio: np.ndarray, peak: float = 0.9, max_gain: float = 50.0) -> np.ndarray:
    """整段录音按最大音量放大（给语音识别用）。"""
    m = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if m <= 0:
        return audio
    return (audio * min(max_gain, peak / m)).astype(np.float32)
