# 随时语音提问 Claude

一个后台常驻的小程序，配合 **Claude 桌面客户端**使用，用的是你自己的 Claude 订阅，不需要 API key。

在任何窗口里**按住右 Ctrl 说话，松开后**，它会：

```
本地语音识别成文字 → 自动切到 Claude 窗口 → 粘贴到输入框 → 发送
```

- **随时可用**：全局热键，正在用什么程序都不用管。
- **两种按法**：按住说话、松开发送；或者轻按一次开始，说完再按一次结束（适合长问题）。录音中按 `Esc` 取消。
- **录音不上传**：语音识别在本机运行（faster-whisper），只有识别出的文字会发给 Claude。
- **Claude 没开也行**：会自动帮你打开 Claude 桌面版。
- **也能给别的窗口用**：设成 `target = "active"` 后，文字会直接打进当前窗口，比如终端里的 Claude Code 或浏览器里的 claude.ai。

## 安装（Windows，用你已有的 miniforge）

先装好并登录 [Claude 桌面版](https://claude.com/download)。然后打开 **Miniforge Prompt**：

```bat
conda create -n claude-voice python=3.12 -y
conda activate claude-voice
cd 本项目所在文件夹
pip install -r requirements.txt
```

## 运行

双击 `start.bat`，或在 Miniforge Prompt 里：

```bat
conda activate claude-voice
python voice_claude.py
```

第一次启动会下载语音识别模型（small 约 480 MB），之后就很快了。看到“准备好了”后：

| 操作 | 效果 |
|---|---|
| 按住 **右 Ctrl** 说话，松开 | 识别后发给 Claude |
| 轻按一次 **右 Ctrl**，说完再按一次 | 适合较长的问题 |
| 录音中按 **Esc** | 取消这次录音 |
| 在程序窗口按 **Ctrl+C** | 退出 |

听到“嘀↑”表示开始录音，“嘀↓”表示录音结束。

## 调整

所有设置都在 `config.toml` 里，有中文注释。常改的：

- `hotkey`：换热键，比如 `alt_r`、`f8`、`caps_lock`。
- `auto_send = false`：只粘贴不发送，你检查一下再自己按回车。
- `new_chat_shortcut`：想每个问题都开新对话，就填 Claude 的新对话快捷键。
- `language = "zh"`：只说中文时填上，识别更快更稳。
- `whisper_model`：电脑慢就改 `base`，想更准改 `medium`。
- `target = "active"`：输入到当前窗口，不切换到 Claude。

## 常见问题

- **文字没进输入框**：Claude 窗口被切到前台后，光标一般还在输入框里。如果没有，在 `config.toml` 里设 `click_composer = true`，程序会先点一下输入框；位置不对就调 `composer_position`。
- **按热键没反应**：如果前台是“以管理员身份运行”的程序，普通权限收不到按键。用管理员身份运行 `start.bat` 即可。
- **识别成繁体**：设 `language = "zh"`。
- **找不到 Claude**：在 `config.toml` 里把 `claude_path` 填成 `claude.exe` 的完整路径。
- **识别太慢**：把 `whisper_model` 换成 `base` 或 `tiny`。
- **有 NVIDIA 显卡但提示缺少 cublas / CUDA 运行库**：程序会自动改用 CPU。想用显卡加速，需要按 [faster-whisper 的说明](https://github.com/SYSTRAN/faster-whisper#gpu)装好 CUDA 12 的 cuBLAS 和 cuDNN 9。CPU 用 small 模型一般也够快。

## 文件

- `voice_claude.py`：主程序
- `config.toml`：设置
- `requirements.txt`：依赖
- `start.bat`：Windows 一键启动
