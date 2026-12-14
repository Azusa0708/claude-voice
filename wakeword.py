"""唤醒词：一直在本地听麦克风，听到唤醒词（默认 "Hey Claude"）后开始录音，
说完停顿一下就自动结束，把录音交给主程序识别并发送。

用的是 sherpa-onnx 的关键词检测模型（中英文，约 5 MB，CPU 占用很低），
唤醒词可以随意改，不需要训练。模型第一次使用时自动下载到 models/ 文件夹。
"""

from __future__ import annotations

import collections
import difflib
import queue
import re
import shutil
import tarfile
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Callable

import numpy as np
import sounddevice as sd

from audio import AutoGain, device_name, resolve_device, rms

HERE = Path(__file__).resolve().parent
MODELS_DIR = HERE / "models"
MODEL_NAME = "sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20"
MODEL_URL = f"https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/{MODEL_NAME}.tar.bz2"
MODEL_FILES = {
    "encoder": "encoder-epoch-13-avg-2-chunk-16-left-64.int8.onnx",
    "decoder": "decoder-epoch-13-avg-2-chunk-16-left-64.onnx",
    "joiner": "joiner-epoch-13-avg-2-chunk-16-left-64.int8.onnx",
    "tokens": "tokens.txt",
    "lexicon": "en.phone",
}
SAMPLE_RATE = 16000
CHUNK = 1600  # 100 ms


def model_dir() -> Path:
    return MODELS_DIR / MODEL_NAME


def ensure_model(log: Callable[[str], None] = print) -> Path:
    d = model_dir()
    if all((d / f).exists() for f in MODEL_FILES.values()):
        return d
    log("首次使用唤醒词，正在下载模型（约 33 MB）…")
    d.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "kws.tar.bz2"
        urllib.request.urlretrieve(MODEL_URL, archive)
        wanted = {f"{MODEL_NAME}/{f}" for f in MODEL_FILES.values()}
        with tarfile.open(archive, "r:bz2") as tar:
            for member in tar.getmembers():
                if member.name in wanted and member.isfile():
                    src = tar.extractfile(member)
                    with open(d / Path(member.name).name, "wb") as out:
                        shutil.copyfileobj(src, out)
    missing = [f for f in MODEL_FILES.values() if not (d / f).exists()]
    if missing:
        raise RuntimeError(f"唤醒词模型下载不完整，缺少：{missing}")
    log("唤醒词模型下载完成。")
    return d


def variants(word: str) -> list[str]:
    """同一个唤醒词的几种常见读法，都算唤醒（比如中文口音把 Claude 读成“克劳德”）。"""
    w = word.strip().upper()
    out = [w]
    if "CLAUDE" in w:
        out += [w.replace("CLAUDE", x) for x in ("CLOUD", "CLAW", "CROWD")]
        if w.startswith("HEY "):
            out.append("HI " + w[4:])
        if w == "HEY CLAUDE":
            out.append("嘿克劳德")
    return out


def write_keywords(words: list[str], score: float, threshold: float,
                   use_variants: bool = True, name: str = "keywords.txt") -> Path:
    """把唤醒词（中文、英文或混合）转换成模型用的音素，写进 keywords.txt。"""
    import sherpa_onnx

    d = model_dir()
    pairs = []  # (要转换的文字, 显示用的名字)
    for w in words:
        if not w.strip():
            continue
        label = w.strip().upper().replace(" ", "_")
        for v in (variants(w) if use_variants else [w.strip().upper()]):
            pairs.append((v, label))
    token_lists = sherpa_onnx.text2token(
        [p[0] for p in pairs], tokens=str(d / MODEL_FILES["tokens"]),
        tokens_type="phone+ppinyin", lexicon=str(d / MODEL_FILES["lexicon"]),
    )
    lines, seen = [], set()
    for (text, label), toks in zip(pairs, token_lists):
        if not toks:
            raise ValueError(f"唤醒词“{text}”无法识别：英文单词要在词典里，中文请用汉字。")
        key = " ".join(toks)
        if key in seen:
            continue
        seen.add(key)
        lines.append(f"{key} :{score} #{threshold} @{label}")
    path = d / name
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def make_spotter(keywords: Path):
    import sherpa_onnx

    d = model_dir()
    return sherpa_onnx.KeywordSpotter(
        tokens=str(d / MODEL_FILES["tokens"]),
        encoder=str(d / MODEL_FILES["encoder"]),
        decoder=str(d / MODEL_FILES["decoder"]),
        joiner=str(d / MODEL_FILES["joiner"]),
        keywords_file=str(keywords),
        num_threads=1,
    )


def wake_targets(words: list[str]) -> tuple[list[str], list[str]]:
    """二次确认时要找的词：英文单词（较长的那些）和中文字串。"""
    en, zh = [], []
    for w in words:
        for tok in re.findall(r"[A-Za-z']+", w):
            if len(tok) >= 4:
                en.append(tok.lower())
        zh += re.findall(r"[\u4e00-\u9fff]+", w)
        if "CLAUDE" in w.upper():
            en += ["cloud", "clouds", "claw", "claws", "clawed", "crowd", "crowds", "crowed", "clod", "clyde"]
            zh += ["克劳德", "克洛德", "克劳的"]
    return en, zh


def wake_text_match(text: str, words: list[str]) -> bool:
    en, zh = wake_targets(words)
    low = text.lower()
    for tok in re.findall(r"[a-z']+", low):
        for t in en:
            if tok == t or (len(tok) >= 4 and difflib.SequenceMatcher(None, tok, t).ratio() >= 0.75):
                return True
    for t in zh:
        if t in text or any(difflib.SequenceMatcher(None, seg, t).ratio() >= 0.67
                            for seg in re.findall(r"[\u4e00-\u9fff]+", text)):
            return True
    return False


class Detector:
    """唤醒检测，三条路：

    1. 关键词检测器很有把握：直接唤醒（最快）。
    2. 灵敏的关键词检测器觉得“像”：把最近 2.5 秒交给语音识别确认。
    3. 听到一句很短的话（0.4~2.5 秒，前后有停顿）：也交给语音识别听一遍，
       看是不是唤醒词。这条不依赖关键词模型，对口音和小声更宽容。
    """

    LOOSE_THRESHOLD = 0.05

    def __init__(self, cfg: dict, verify=None, log=print, loose: bool | None = None):
        self.cfg = cfg
        self.verify = verify if cfg.get("wake_verify", True) else None
        self.log = log
        variants_on = cfg.get("wake_variants", True)
        self.strict = make_spotter(write_keywords(
            cfg["wake_words"], cfg["wake_score"], cfg["wake_threshold"], variants_on, "keywords.txt"))
        use_loose = self.verify is not None or cfg.get("wake_debug") if loose is None else loose
        self.loose = make_spotter(write_keywords(
            cfg["wake_words"], cfg["wake_score"], self.LOOSE_THRESHOLD, variants_on, "keywords_loose.txt")
        ) if use_loose else None
        self.ring = collections.deque(maxlen=25)  # 最近 2.5 秒
        self.use_vad = self.verify is not None and cfg.get("wake_vad", True)
        self.levels = collections.deque(maxlen=100)
        self.reset()

    def reset(self):
        self.s_strict = self.strict.create_stream()
        self.s_loose = self.loose.create_stream() if self.loose else None
        self.pending: tuple[str, int] | None = None
        self.ring.clear()
        self.utt: list[np.ndarray] | None = None  # 正在听的一句话
        self.loud = 0
        self.silent = 0
        self.quiet = 0
        self.too_long = False

    @staticmethod
    def _step(spotter, stream, samples):
        stream.accept_waveform(SAMPLE_RATE, samples)
        hit = None
        while spotter.is_ready(stream):
            spotter.decode_stream(stream)
            if r := spotter.get_result(stream):
                hit = r
                spotter.reset_stream(stream)
        return hit

    def feed(self, samples: np.ndarray, raw_level: float | None = None):
        """返回 None，或 (类型, 唤醒词, 确认时听到的文字)。
        类型：strict 直接唤醒 / verified 二次确认通过 / rejected 确认没通过 / near 差一点（没开二次确认）"""
        self.ring.append(samples)
        hit = self._step(self.strict, self.s_strict, samples)
        if hit:
            self.reset()
            return ("strict", hit, "")
        level = rms(samples) if raw_level is None else raw_level
        short_utterance = self._vad(samples, level) if self.use_vad else None
        if not self.loose:
            return None
        loose_hit = self._step(self.loose, self.s_loose, samples)
        if loose_hit and not self.pending:
            self.pending = (loose_hit, 4)  # 再等 0.4 秒，看严格检测器会不会也触发
            return None
        if not self.pending:
            if short_utterance is not None:
                ok, text = self.verify(short_utterance)
                label = self.cfg["wake_words"][0].upper().replace(" ", "_")
                # 单独的一句话要短，才算唤醒词（避免“云真好看”这类整句话里碰巧有相近的词）
                words = re.findall(r"[A-Za-z']+|[\u4e00-\u9fff]", text)
                if ok and len(words) <= 6:
                    self.reset()
                    return ("verified", label, text)
                return ("rejected", label, text)
            return None
        label, left = self.pending
        if left > 1:
            self.pending = (label, left - 1)
            return None
        self.pending = None
        if not self.verify:
            return ("near", label, "")
        ok, text = self.verify(np.concatenate(self.ring))
        if ok:
            self.reset()
            return ("verified", label, text)
        return ("rejected", label, text)

    def _vad(self, samples: np.ndarray, level: float) -> np.ndarray | None:
        """按（放大前的）音量切出一句话；前后都有停顿的短话（像单独说一句唤醒词）就返回它的音频。"""
        self.levels.append(level)
        if len(self.levels) < 10:
            return None
        noise = float(np.percentile(self.levels, 15))
        loud = level > max(noise * 2.5, 1e-5)
        if self.utt is None:
            if not loud:
                self.quiet += 1
                self.loud = 0
                return None
            self.loud += 1
            if self.loud >= 2:
                if self.quiet >= 6:  # 前面安静了 0.6 秒以上，才可能是单独说的唤醒词
                    self.utt = list(self.ring)[-4:]  # 往前多带 0.2 秒，免得切掉开头
                    self.silent = 0
                    self.too_long = False
                self.quiet = 0
            return None
        self.utt.append(samples)
        self.silent = 0 if loud else self.silent + 1
        if len(self.utt) > 30:
            self.too_long = True  # 超过 3 秒，不是唤醒词；等它说完
            self.utt = self.utt[-10:]
        if self.silent < 5:  # 还没停顿 0.5 秒
            return None
        clip, too_long = self.utt, self.too_long
        self.utt, self.loud, self.quiet = None, 0, self.silent
        speech = len(clip) - self.silent - 2
        if too_long or not (4 <= speech <= 22):
            return None
        return np.concatenate(clip)


class WakeListener(threading.Thread):
    """后台线程：待机时检测唤醒词；唤醒后录音，直到说完（静音一段时间）为止。"""

    def __init__(self, cfg: dict, *, on_wake, on_audio, on_cancel, is_busy, verify=None, log=print):
        super().__init__(daemon=True)
        self.cfg = cfg
        self.verify = verify          # 二次确认：传入一小段音频，返回 (是不是唤醒词, 听到的文字)
        self.on_wake = on_wake        # 听到唤醒词
        self.on_audio = on_audio      # 一段问题录完了，参数是 float32 音频
        self.on_cancel = on_cancel    # 唤醒后没说话或被取消
        self.is_busy = is_busy        # 主程序正在热键录音/识别/发送时，暂不检测
        self.log = log
        self.running = True
        self.recording = False
        self._finish = threading.Event()
        self._cancel = threading.Event()
        self.error: Exception | None = None

    # ---- 主程序调用
    def stop(self):
        self.running = False

    def finish_now(self):
        self._finish.set()

    def cancel_now(self):
        self._cancel.set()

    # ---- 线程
    def run(self):
        try:
            self._run()
        except Exception as e:
            self.error = e
            self.log(f"唤醒词出错：{e}")

    def _run(self):
        ensure_model(self.log)
        detector = Detector(self.cfg, verify=self.verify, log=self.log)
        debug = bool(self.cfg.get("wake_debug"))
        frames, peak, last_report = 0, 0.0, time.monotonic()
        chunks: queue.Queue[np.ndarray] = queue.Queue()
        levels = collections.deque(maxlen=100)  # 最近 10 秒的音量，用来估计环境噪音
        agc = AutoGain(max_gain=self.cfg["max_gain"]) if self.cfg.get("auto_gain", True) else None
        device = resolve_device(self.cfg.get("input_device"))

        with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", blocksize=CHUNK,
                            device=device, callback=lambda data, *_: chunks.put(data[:, 0].copy())):
            self.log(f"唤醒词已开启（{device_name(device)}）：说“{' / '.join(self.cfg['wake_words'])}”，听到提示音后提问。")
            while self.running:
                try:
                    raw = chunks.get(timeout=0.5)
                except queue.Empty:
                    continue
                samples = agc(raw) if agc else raw
                if debug:
                    frames += 1
                    peak = max(peak, rms(raw))
                    if time.monotonic() - last_report > 2:
                        hint = "（麦克风几乎没声音！）" if peak < 0.0005 else ""
                        busy = "，主程序忙，暂停检测" if self.is_busy() else ""
                        gain = f"，自动放大 {agc.gain:.0f} 倍" if agc else ""
                        self.log(f"[调试] 2 秒内收到 {frames} 段音频，原始最大音量 {peak:.4f}{gain}{hint}{busy}")
                        frames, peak, last_report = 0, 0.0, time.monotonic()
                if self.is_busy():
                    continue
                levels.append(rms(samples))
                event = detector.feed(samples, rms(raw))
                if event is None:
                    continue
                kind, label, text = event
                if kind == "rejected":
                    if debug:
                        self.log(f"[调试] 差一点：二次确认听到的是“{text}”，不算唤醒")
                    continue
                if kind == "near":
                    if debug:
                        self.log(f"[调试] 差一点：{label}（把 wake_threshold 调小，或打开 wake_verify）")
                    continue
                how = "，二次确认通过" if kind == "verified" else ""
                self.log(f"听到唤醒词：{label}{how}")
                # 取较安静的那部分当作环境噪音（说话之间总有停顿）
                noise = float(np.percentile(levels, 15)) if levels else 0.0
                self._record(chunks, noise, agc.gain if agc else 1.0)
                # 录完后清掉检测器里残留的声音，避免把刚才的话又当成唤醒词
                detector.reset()
                _drain(chunks)

    def _record(self, chunks: queue.Queue, noise: float, gain: float):
        cfg = self.cfg
        self._finish.clear()
        self._cancel.clear()
        self.recording = True
        self.on_wake()
        threshold = max(noise * cfg["wake_noise_ratio"], cfg["wake_min_level"])
        skip = 3  # 前 0.3 秒是提示音，不算
        audio, speech_chunks, silent_chunks = [], 0, 0
        need_silence = int(cfg["wake_silence"] * 10)
        no_speech_limit = int(cfg["wake_no_speech_timeout"] * 10)
        max_chunks = int(cfg["wake_max_seconds"] * 10)
        _drain(chunks)
        try:
            n = 0
            while self.running and not self._cancel.is_set():
                if self._finish.is_set():
                    break
                try:
                    samples = chunks.get(timeout=0.5)
                except queue.Empty:
                    continue
                n += 1
                if n <= skip:
                    continue
                samples = np.clip(samples * gain, -1.0, 1.0)  # 录音期间固定用唤醒时的放大倍数
                audio.append(samples)
                if rms(samples) > threshold:
                    speech_chunks += 1
                    silent_chunks = 0
                elif speech_chunks >= 2:
                    silent_chunks += 1
                if speech_chunks >= 2 and silent_chunks >= need_silence:
                    break  # 说完了
                if speech_chunks < 2 and n >= no_speech_limit:
                    self.log("唤醒后没听到说话，已取消。")
                    self.on_cancel()
                    return
                if n >= max_chunks:
                    break
            if self._cancel.is_set() or not self.running or not audio:
                self.on_cancel()
                return
            self.on_audio(np.concatenate(audio))
        finally:
            self.recording = False


def _drain(q: queue.Queue):
    try:
        while True:
            q.get_nowait()
    except queue.Empty:
        pass


# ---------------------------------------------------------------- 测试模式
def test_mode():
    """python wakeword.py：实时显示麦克风音量和唤醒检测结果，用来调参数。"""
    import sys

    from voice_claude import Transcriber, load_config

    if sys.stdout:
        sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config()
    ensure_model()
    verify = None
    if cfg.get("wake_verify", True):
        tr = Transcriber(cfg)
        verify = lambda audio: tr.verify_wake(audio, cfg["wake_words"])  # noqa: E731
    detector = Detector(cfg, verify=verify, loose=True)
    device = resolve_device(cfg.get("input_device"))
    agc = AutoGain(max_gain=cfg["max_gain"]) if cfg.get("auto_gain", True) else None
    print(f"麦克风：{device_name(device)}（可以在 config.toml 的 input_device 里换，list_mics.bat 列出所有麦克风）")
    print(f"自动放大：{'开，最多 %d 倍' % cfg['max_gain'] if agc else '关'}")
    print(f"唤醒词：{cfg['wake_words']}，wake_threshold = {cfg['wake_threshold']}，"
          f"二次确认：{'开' if verify else '关'}")
    print("对着麦克风说唤醒词试试，每次之间停一两秒。按 Ctrl+C 结束。\n")
    chunks: queue.Queue[np.ndarray] = queue.Queue()
    last_print = 0.0
    peak = 0.0
    stats = collections.Counter()
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", blocksize=CHUNK,
                        device=device, callback=lambda data, *_: chunks.put(data[:, 0].copy())):
        try:
            while True:
                try:
                    x = chunks.get(timeout=0.3)  # 带超时，Windows 上 Ctrl+C 才能生效
                except queue.Empty:
                    continue
                raw_level = rms(x)
                peak = max(peak, raw_level)
                if agc:
                    x = agc(x)
                event = detector.feed(x, raw_level)
                if event:
                    kind, label, text = event
                    stats[kind] += 1
                    msg = {
                        "strict": f"✅ 唤醒成功：{label}",
                        "verified": f"✅ 唤醒成功（二次确认听到“{text}”）",
                        "rejected": f"…差一点，但二次确认听到的是“{text}”，不算",
                        "near": f"…差一点：{label}（打开 wake_verify 或把 wake_threshold 调小）",
                    }[kind]
                    print("\r" + msg + " " * 30)
                    _drain(chunks)  # 二次确认期间攒下的声音不要了
                now = time.monotonic()
                if now - last_print > 0.3:
                    # 用对数刻度画音量条，很小的声音也能看出变化
                    db = 20 * np.log10(max(peak, 1e-6))
                    bar = "█" * max(0, min(30, int((db + 80) / 2)))
                    gain = f" 放大{agc.gain:4.0f}倍" if agc else ""
                    level = " 没有声音" if peak < 0.00005 else ""
                    print(f"\r原始音量 {peak:.4f} {bar:<30}{gain}{level}   ", end="", flush=True)
                    peak, last_print = 0.0, now
        except KeyboardInterrupt:
            ok = stats["strict"] + stats["verified"]
            print(f"\n结束。共唤醒 {ok} 次（直接 {stats['strict']} 次，二次确认 {stats['verified']} 次），"
                  f"没通过确认 {stats['rejected']} 次。")


def list_mode():
    import sys

    from audio import list_input_devices

    if sys.stdout:
        sys.stdout.reconfigure(encoding="utf-8")
    print("可用的麦克风（把编号或名字的一部分填到 config.toml 的 input_device 里，或在托盘菜单里选）：\n")
    default = sd.default.device[0]
    for i, name in list_input_devices():
        print(f"  {i:3d}  {name}{'   ← 当前默认' if i == default else ''}")


if __name__ == "__main__":
    import sys

    list_mode() if "--list" in sys.argv else test_mode()

