# 随时语音提问 Claude

一个后台常驻的小程序，配合 **Claude 桌面客户端**使用，用的是你自己的 Claude 订阅，不需要 API key。

在任何窗口里**按住右 Ctrl 说话，松开后**，它会：

```
本地语音识别成文字 → 切到 Claude 窗口 → 开一个新对话 → 粘贴并发送
```

- **随时可用**：全局热键，正在用什么程序都不用管。
- **两种按法**：按住说话、松开发送；或者轻按一次开始，说完再按一次结束（适合长问题）。录音中按 `Esc` 取消。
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

程序同一时间只会运行一个，重复启动不会多开。第一次启动会下载语音识别模型（small 约 480 MB）。

## 使用

| 操作 | 效果 |
|---|---|
| 按住 **右 Ctrl** 说话，松开 | 识别后发给 Claude |
| 轻按一次 **右 Ctrl**，说完再按一次 | 适合较长的问题 |
| 录音中按 **Esc** | 取消这次录音 |

听到“嘀↑”表示开始录音，“嘀↓”表示录音结束。托盘图标的颜色：

- 灰色：等待中
- 红色：正在录音
- 橙色：正在识别
- 蓝色：正在发送到 Claude

## 托盘菜单

右键托盘图标（如果看不到，点任务栏右下角的 `^`）：

- **启用热键**：临时关掉热键，比如玩游戏时。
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
- `new_chat_keys`：开新对话用的快捷键。默认先按 `Ctrl+1` 切到“对话”页，再按 `Ctrl+N` 新建对话。
- `new_chat_wait`：新对话页面打开要等几秒，如果第一个字没打进去就调大。

## 常见问题

- **按热键没反应**：如果前台是“以管理员身份运行”的程序，普通权限收不到按键。可以右键 `start_background.bat` 用管理员身份运行。
- **文字没进输入框**：开新对话时 Claude 会自动把光标放进输入框；如果没有，把 `new_chat_wait` 调大一点。不开新对话时，可以设 `click_composer = true`。
- **识别成繁体**：设 `language = "zh"`。
- **找不到 Claude**：在 `config.toml` 里把 `claude_path` 填成 `claude.exe` 的完整路径。
- **有 NVIDIA 显卡但提示缺少 cublas / CUDA 运行库**：程序会自动改用 CPU。想用显卡加速，需要按 [faster-whisper 的说明](https://github.com/SYSTRAN/faster-whisper#gpu)装好 CUDA 12 的 cuBLAS 和 cuDNN 9。CPU 用 small 模型一般也够快。
- **后台运行时出了问题**：右键托盘图标选“打开日志”，或者退出后用 `start.bat` 启动看报错。

## 文件

- `voice_claude.py`：主程序
- `autostart.py`：开机自启的设置和取消
- `config.example.toml`：设置模板（你的设置在 `config.toml`，不会被 `git pull` 覆盖）
- `requirements.txt`：依赖
- `*.bat`：Windows 启动脚本
