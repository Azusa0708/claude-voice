# 随时语音提问 Claude

一个后台常驻的小程序，配合 **Claude 桌面客户端**使用，用的是你自己的 Claude 订阅，不需要 API key。

在任何窗口里**按住右 Ctrl 说话**，或者**说一声 “Hey Claude”**，它会：

```
本地语音识别成文字 → 切到 Claude 窗口 → 开一个新对话 → 粘贴并发送
```

- **随时可用**：全局热键，正在用什么程序都不用管。
- **唤醒词**：说 “Hey Claude”，**停一下**，听到“嘀”一声后说问题，说完停顿一秒就自动发送。完全在本机识别。
- **热键**：按住说话、松开发送；或者轻按一次开始，说完再按一次结束（适合长问题）。录音中按 `Esc` 取消。
- **托盘图标**：任务栏右下角的麦克风图标显示状态，右键可以切换设置、退出。
- **后台静默运行、开机自启**：没有黑色命令行窗口。
- **录音不上传**：语音识别在本机运行（faster-whisper），只有识别出的文字会发给 Claude。
- **也能给别的窗口用**：切到“输入到当前窗口”后，文字会直接打进当前窗口，比如终端里的 Claude Code。

## 安装（Windows，用你已有的 miniforge）

先装好并登录 [Claude 桌面版](https://claude.com/download)。然后打开 **Miniforge Prompt**：

```bat
conda create -n claude-voice python=3.12 -y
conda activate claude-voice
cd 本项目所在文件夹
pip install -r requirements.txt
```

## 运行

| 文件 | 作用 |
|---|---|
| `install_autostart.bat` | **推荐**：设置开机自启，并马上在后台启动 |
| `uninstall_autostart.bat` | 取消开机自启 |
| `start_background.bat` | 只这一次在后台启动（不设开机自启） |
| `start.bat` | 带命令行窗口启动，能看到识别结果和报错，排查问题时用 |
| `start_debug.bat` | 同上，并且每 2 秒显示一次麦克风音量和唤醒词“差一点”的情况 |
| `wake_test.bat` | 只测试唤醒词：实时显示音量，说唤醒词看能不能检测到 |
| `list_mics.bat` | 列出电脑上所有麦克风 |

程序同一时间只会运行一个，重复启动不会多开。第一次启动会下载语音识别模型（small 约 480 MB）。

## 使用

| 操作 | 效果 |
|---|---|
| 说 **Hey Claude**，听到“嘀”后说问题，说完停顿一下 | 自动识别后发给 Claude |
| 唤醒后想马上结束 | 按一下 **右 Ctrl** |
| 按住 **右 Ctrl** 说话，松开 | 识别后发给 Claude |
| 轻按一次 **右 Ctrl**，说完再按一次 | 适合较长的问题 |
| 录音中按 **Esc** | 取消这次录音（热键和唤醒词都适用） |

听到“嘀↑”表示开始录音，“嘀↓”表示录音结束。托盘图标的颜色：

- 灰色：等待中
- 红色：正在录音
- 橙色：正在识别
- 蓝色：正在发送到 Claude

## 托盘菜单

右键托盘图标（如果看不到，点任务栏右下角的 `^`）：

- **启用热键和唤醒词**：临时全部关掉，比如开会或玩游戏时。
- **唤醒词：Hey Claude**：单独开关唤醒词，热键照常可用。
- **麦克风**：选用哪个麦克风，默认跟随系统。
- **发送到 Claude 桌面版 / 输入到当前窗口**：选择文字发到哪里。
- **每次提问开新对话**：打开时，每个问题都会在 Claude 的普通对话里新开一个；关掉则接着当前对话问。
- **自动发送**：关掉后只粘贴不发送，你检查一下再自己按回车。
- **开机自动启动**、**打开设置文件**、**打开日志**、**退出**。

菜单里的开关会立即生效，并自动保存到 `config.toml`。

## 更多设置

第一次运行时会从 `config.example.toml` 复制出 `config.toml`，更多设置都在里面，有中文注释，改完右键托盘图标退出再重新启动即可。常改的：

- `hotkey`：换热键，比如 `alt_r`、`f8`、`caps_lock`。
- `language = "zh"`：只说中文时填上，识别更快更稳。
- `whisper_model`：电脑慢就改 `base`，想更准改 `medium`。
- `wake_words`：换唤醒词，中英文都可以，比如 `["HEY CLAUDE", "你好克劳德"]`，不需要训练。
- `wake_threshold`：叫不醒就调小（比如 0.1），经常误触发就调大（比如 0.3）。
- `wake_variants`：默认也接受 “Hey Cloud”、“Hi Claude”、“嘿克劳德” 这些读法。
- `wake_verify` / `wake_vad`：唤醒词的两道“补救”，见下面的说明。

### 唤醒词是怎么判断的

有三条路，任何一条通过都算唤醒：

1. **关键词检测器很有把握**：马上唤醒。
2. **关键词检测器觉得“有点像”**：用语音识别把最近 2.5 秒再听一遍，听出来是 “Hey Claude”（或 Hey Cloud、嘿克劳德等）才算。
3. **你单独说了一句很短的话**（前后都有停顿）：直接用语音识别听一遍是不是唤醒词。这条不依赖关键词模型，对口音和小声最宽容。

第 2、3 条要多等大约 1 秒才会“嘀”，而且只在听到短句时才用一下 CPU。如果你经常在电脑旁边打电话、开会，觉得 CPU 占用高，可以把 `wake_vad` 关掉。
- `new_chat_keys`：开新对话用的快捷键。默认先按 `Ctrl+1` 切到“对话”页，再按 `Ctrl+N` 新建对话。
- `new_chat_wait`：新对话页面打开要等几秒，如果第一个字没打进去就调大。

## 常见问题

- **按热键没反应**：如果前台是“以管理员身份运行”的程序，普通权限收不到按键。可以右键 `start_background.bat` 用管理员身份运行。
- **文字没进输入框**：开新对话时 Claude 会自动把光标放进输入框；如果没有，把 `new_chat_wait` 调大一点。不开新对话时，可以设 `click_composer = true`。
- **唤醒不了**：说完 “Hey Claude” 停一下再说问题。然后运行 `wake_test.bat`，说几次 “Hey Claude”，它会显示每次是怎么唤醒的、语音识别听到了什么。音量条不动说明麦克风没收到声音，换一个麦克风试试（托盘菜单或 `input_device`）；出现“差一点”就把 `config.toml` 里的 `wake_threshold` 调小（比如 0.1）。
- **麦克风声音很小**（比如 EarPods 在 Windows 上）：程序默认会自动放大（`auto_gain`，最多 `max_gain` 倍）。如果放大到 200 倍还是不行，可以把 `max_gain` 调到 500，或者换一个麦克风。
- **唤醒后录个不停**：周围比较吵时，把 `wake_min_level` 调大一点（比如 0.02）。也可以随时按右 Ctrl 结束。
- **说完问题前就被截断**：把 `wake_silence` 调大一点（比如 1.5）。
- **识别成繁体**：设 `language = "zh"`。
- **找不到 Claude**：在 `config.toml` 里把 `claude_path` 填成 `claude.exe` 的完整路径。
- **有 NVIDIA 显卡但提示缺少 cublas / CUDA 运行库**：程序会自动改用 CPU。想用显卡加速，需要按 [faster-whisper 的说明](https://github.com/SYSTRAN/faster-whisper#gpu)装好 CUDA 12 的 cuBLAS 和 cuDNN 9。CPU 用 small 模型一般也够快。
- **后台运行时出了问题**：右键托盘图标选“打开日志”，或者退出后用 `start.bat` 启动看报错。

## 文件

- `voice_claude.py`：主程序
- `audio.py`：选麦克风、自动放大音量
- `wakeword.py`：唤醒词（基于 [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) 的关键词检测）
- `autostart.py`：开机自启的设置和取消
- `config.example.toml`：设置模板（你的设置在 `config.toml`，不会被 `git pull` 覆盖）
- `requirements.txt`：依赖
- `*.bat`：Windows 启动脚本
