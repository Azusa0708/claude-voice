"""开机自启：在 Windows“启动”文件夹里放一个快捷方式，用 pythonw 无窗口运行。

用法（在 claude-voice 环境里）：
  python autostart.py install     设置开机自启，并马上在后台启动
  python autostart.py uninstall   取消开机自启
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "voice_claude.py"
SHORTCUT_NAME = "Claude 语音提问.lnk"


def startup_dir() -> Path:
    return Path(os.environ["APPDATA"]) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"


def shortcut_path() -> Path:
    return startup_dir() / SHORTCUT_NAME


def pythonw() -> Path:
    exe = Path(sys.executable)
    candidate = exe.with_name("pythonw.exe")
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"找不到 pythonw.exe（在 {exe.parent} 里）")


def is_enabled() -> bool:
    return shortcut_path().exists()


def enable(start_now: bool = True) -> Path:
    import win32com.client

    lnk = shortcut_path()
    lnk.parent.mkdir(parents=True, exist_ok=True)
    shell = win32com.client.Dispatch("WScript.Shell")
    sc = shell.CreateShortcut(str(lnk))
    sc.TargetPath = str(pythonw())
    sc.Arguments = f'"{SCRIPT}"'
    sc.WorkingDirectory = str(HERE)
    sc.Description = "按住右 Ctrl 说话，向 Claude 提问"
    sc.Save()
    if start_now:
        os.startfile(str(lnk))
    return lnk


def disable():
    lnk = shortcut_path()
    if lnk.exists():
        lnk.unlink()


if __name__ == "__main__":
    if sys.platform != "win32":
        sys.exit("开机自启脚本目前只支持 Windows。")
    if sys.stdout:
        sys.stdout.reconfigure(encoding="utf-8")
    cmd = sys.argv[1] if len(sys.argv) > 1 else "install"
    if cmd == "install":
        lnk = enable(start_now=True)
        print(f"已设置开机自启：{lnk}")
        print("程序已在后台启动，看任务栏右下角的麦克风图标（可能藏在 ^ 里）。")
    elif cmd == "uninstall":
        disable()
        print("已取消开机自启。正在运行的程序可以右键托盘图标选“退出”。")
    else:
        sys.exit(__doc__)
