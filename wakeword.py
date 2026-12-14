"""唤醒词：一直在本地听麦克风，听到唤醒词（默认 "Hey Claude"）后开始录音，
说完停顿一下就自动结束，把录音交给主程序识别并发送。

用的是 sherpa-onnx 的关键词检测模型（中英文，约 5 MB，CPU 占用很低），
唤醒词可以随意改，不需要训练。模型第一次使用时自动下载到 models/ 文件夹。
"""

from __future__ import annotations

import collections
import queue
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


def write_keywords(words: list[str], score: float, threshold: float) -> Path:
    """把唤醒词（中文、英文或混合）转换成模型用的音素，写进 keywords.txt。"""
    import sherpa_onnx

    d = model_dir()
    texts = [w.strip().upper() for w in words if w.strip()]
    token_lists = sherpa_onnx.text2token(
        texts, tokens=str(d / MODEL_FILES["tokens"]),
        tokens_type="phone+ppinyin", lexicon=str(d / MODEL_FILES["lexicon"]),
    )
    lines = []
    for text, toks in zip(texts, token_lists):
        if not toks:
            raise ValueError(f"唤醒词“{text}”无法识别：英文单词要在词典里，中文请用汉字。")
        label = text.replace(" ", "_")
        lines.append(f"{' '.join(toks)} :{score} #{threshold} @{label}")
    path = d / "keywords.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


class WakeListener(threading.Thread):
    """后台线程：待机时检测唤醒词；唤醒后录音，直到说完（静音一段时间）为止。"""

    def __init__(self, cfg: dict, *, on_wake, on_audio, on_cancel, is_busy, log=print):
        super().__init__(daemon=True)
        self.cfg = cfg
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
        import sherpa_onnx

        d = ensure_model(self.log)
        keywords = write_keywords(self.cfg["wake_words"], self.cfg["wake_score"], self.cfg["wake_threshold"])
        kws = sherpa_onnx.KeywordSpotter(
            tokens=str(d / MODEL_FILES["tokens"]),
            encoder=str(d / MODEL_FILES["encoder"]),
            decoder=str(d / MODEL_FILES["decoder"]),
            joiner=str(d / MODEL_FILES["joiner"]),
            keywords_file=str(keywords),
            num_threads=1,
        )
        stream = kws.create_stream()
        chunks: queue.Queue[np.ndarray] = queue.Queue()
        levels = collections.deque(maxlen=100)  # 最近 10 秒的音量，用来估计环境噪音

        with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", blocksize=CHUNK,
                            callback=lambda data, *_: chunks.put(data[:, 0].copy())):
            self.log(f"唤醒词已开启：说“{' / '.join(self.cfg['wake_words'])}”，听到提示音后提问。")
            while self.running:
                try:
                    samples = chunks.get(timeout=0.5)
                except queue.Empty:
                    continue
                if self.is_busy():
                    continue
                levels.append(_rms(samples))
                stream.accept_waveform(SAMPLE_RATE, samples)
                hit = None
                while kws.is_ready(stream):
                    kws.decode_stream(stream)
                    if result := kws.get_result(stream):
                        hit = result
                        kws.reset_stream(stream)
                if not hit:
                    continue
                self.log(f"听到唤醒词：{hit}")
                # 取较安静的那部分当作环境噪音（说话之间总有停顿）
                noise = float(np.percentile(levels, 15)) if levels else 0.0
                self._record(chunks, noise)
                # 录完后清掉检测器里残留的声音，避免把刚才的话又当成唤醒词
                stream = kws.create_stream()
                _drain(chunks)

    def _record(self, chunks: queue.Queue, noise: float):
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
                audio.append(samples)
                if _rms(samples) > threshold:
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


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x * x))) if len(x) else 0.0


def _drain(q: queue.Queue):
    try:
        while True:
            q.get_nowait()
    except queue.Empty:
        pass
