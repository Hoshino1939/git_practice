# 从 Windows 远程使用树莓派

电脑上打开 PowerShell，登录后就能在树莓派上运行命令。项目里用的是树莓派自带的 **OpenSSH 服务**。在同一局域网内，电脑直接访问树莓派的局域网地址。换到外面的网络后，电脑改用 Tailscale 分配的地址，仍然登录同一台树莓派。

![两种连接路径对照。局域网直接访问树莓派，跨网络通过 Tailscale 访问，两条路径都到达同一个 SSH 服务。](Raspberry%20Pi_picture/ssh-routes.png)

下文用 `pi-lan` 和 `pi-vpn` 作为示例别名。请把尖括号连同里面的文字一起替换为实际值。用户名填树莓派的系统用户名，密码只在终端提示时输入。

## 一、连接同一 Wi-Fi 时，通过局域网直连

### 1. 在树莓派上确认 SSH 服务和地址

让电脑和树莓派接入同一个允许设备互访的局域网。在树莓派本机终端执行以下命令。

```bash
sudo systemctl enable --now ssh
systemctl is-active ssh
ip -4 addr show wlan0
```

第一行启动 SSH 并设置开机自启。第二行返回 `active` 说明服务正在运行。第三行查看无线网卡，找到 `inet` 后、斜杠前的 IPv4 地址。如果无线网卡名称不同，用 `ip -br -4 addr` 查看各网卡，选择接入该 Wi-Fi 的接口。

在电脑的 PowerShell 中检查 SSH 默认端口能否访问。

```powershell
Test-NetConnection <树莓派局域网地址> -Port 22
```

看到 `TcpTestSucceeded : True`，说明电脑能连到该端口。如果失败，先核对地址和 SSH 服务，再检查路由器是否启用了访客网络或设备隔离。即使 Wi-Fi 名称相同，设备也可能无法互访。

### 2. 在电脑上保存连接别名

用文本编辑器打开 Windows 当前用户目录下的 `.ssh/config`。如果文件不存在就新建，文件名为 `config`，没有扩展名。保留已有内容，把下面的配置放在通用的 `Host *` 规则之前。

```sshconfig
Host pi-lan
    HostName <树莓派局域网地址>

Host pi-vpn
    HostName <树莓派的Tailscale地址>

Host pi-lan pi-vpn
    User <树莓派系统用户名>
    Port 22
    HostKeyAlias pi-board
    StrictHostKeyChecking yes
    ServerAliveInterval 20
    ServerAliveCountMax 3
```

暂时只用局域网时，可以先省略 `Host pi-vpn` 和它下面的 `HostName` 一行。第三段原样保留。

- `Host` 是在电脑上输入的简称，`HostName` 是实际连接地址。路由器重新分配地址后，只需更新 `pi-lan` 的 `HostName`。
- `HostKeyAlias pi-board` 让两个入口共用一条主机身份记录。项目把已核对的主机公钥单独保存在设备档案中。这个示例使用 OpenSSH 默认的 `~/.ssh/known_hosts`，原理相同。
- 这组 `ServerAlive` 设置让客户端在连续 20 秒没有收到服务端数据时发送探测。连续 3 次探测没有回应，客户端就会断开。这样能帮助发现失联，不能降低网络延迟。

### 3. 首次核对设备身份，以后直接登录

第一次连接前，在树莓派本机查看 SSH 主机公钥的指纹。

```bash
ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub
```

然后在电脑 PowerShell 中执行下面这条命令。它只对本次连接允许询问是否信任新主机，并指定使用上面核对的密钥类型。

```powershell
ssh -o StrictHostKeyChecking=ask -o HostKeyAlgorithms=ssh-ed25519 pi-lan
```

将提示中的 SHA256 指纹与树莓派本机显示的指纹逐字比较。**一致才输入 `yes`**，随后按提示输入树莓派账户密码。主机指纹用于确认自己连到了哪台机器，账户密码用于证明自己有权登录。以后遇到主机密钥变化警告，先核对设备和系统是否重装。

以后在电脑上运行 `ssh pi-lan` 即可。登录后，在远程终端执行以下命令。

```bash
hostname
whoami
echo "$SSH_CONNECTION"
exit
```

前两行检查当前设备和账户。第三行依次显示客户端地址、客户端端口、服务端地址、服务端端口。**看第三项**，它应当是树莓派的局域网地址。`exit` 会退出远程终端，回到电脑的 PowerShell。

项目中，上传程序和输入文件、启动试跑、取回结果都可以走这条路径。下面用一个文本文件演示如何从电脑上传、远程检查，再下载到不同的文件名。

```powershell
scp ./example.txt pi-lan:example.txt
ssh pi-lan "ls -l example.txt"
scp pi-lan:example.txt ./received.txt
```

练习前在电脑当前目录准备好 `example.txt`，并确认目标位置没有需要保留的同名文件。`pi-lan:` 后的相对路径以远程账户的家目录为起点。

## 二、连接不同 Wi-Fi 时，通过 Tailscale 远程访问

### 1. 为什么换了网络仍能登录

假设树莓派留在原来的 Wi-Fi 下，电脑改连手机热点。原路由器分配的局域网地址通常只能在原网络里使用。让两台设备加入同一个 Tailscale 私有网络后，电脑就能通过树莓派的 **Tailscale 地址**访问它，无需在路由器上把 SSH 端口映射到公网。

Tailscale 负责在两台设备之间建立加密连接，能直连时优先直连，无法直连时可以通过 DERP 中继转发加密流量。项目在切换网络后通过中继成功建立过新的 SSH 会话。中继可能增加延迟，看到 `relay` 并不表示连接失败。

这里继续使用第一部分的 OpenSSH 服务、主机指纹和系统账户，无需另外启用 Tailscale SSH。即使两台设备都已登录 Tailscale，SSH 仍会单独验证树莓派账户。

### 2. 让两台设备加入同一个私有网络

先在能操作树莓派时完成设置。电脑端在 PowerShell 中安装 Tailscale，安装后打开客户端，登录并授权。

```powershell
winget install --id Tailscale.Tailscale -e
```

项目中的树莓派已经配置过 Tailscale 官方 APT 软件源。对于同样配置的 Raspberry Pi OS，可在树莓派终端执行以下命令。如果还没有该软件源，先按 [Tailscale 的 Linux 安装说明](https://tailscale.com/docs/install/linux) 为对应系统配置软件源。

```bash
sudo apt update
sudo apt install tailscale
sudo systemctl enable --now tailscaled
sudo tailscale up
tailscale ip -4
```

按终端提示在浏览器中授权，让树莓派加入电脑所在的 Tailscale 私有网络。最后一行显示树莓派的 Tailscale IPv4 地址。把它填入第一部分配置中 `pi-vpn` 的 `HostName`，保留 `pi-lan` 原来的局域网地址。

如果已经用 `pi-lan` 核对并保存过主机指纹，`pi-vpn` 会沿用这条记录。如果第一次就从外网登录，先按第一部分第 3 步核对指纹，把首次连接命令末尾的 `pi-lan` 换成 `pi-vpn`。

树莓派需要保持开机、联网，且 `ssh` 和 `tailscaled` 都要运行。电脑端也要保持 Tailscale 已连接。项目还在 Windows 端启用了无人值守模式，便于用户注销后保持连接。

### 3. 切换网络后，新建一次 SSH 会话

先退出原来的 SSH 会话，再把电脑切换到另一个网络，让树莓派留在原网络。在电脑 PowerShell 中依次检查。

```powershell
tailscale status
tailscale ping <树莓派的Tailscale地址>
ssh pi-vpn
```

在设备列表中确认树莓派在线，再看 `tailscale ping` 是否收到响应。最后一条命令才是实际登录。登录后再次执行 `echo "$SSH_CONNECTION"`，第三项应变为树莓派的 Tailscale 地址。这样就能确认新会话使用了跨网络入口。

| 可能遇到的问题 | 下一步检查 |
| --- | --- |
| 树莓派显示离线 | 检查供电、网络、两端授权和树莓派的 `tailscaled` 服务。 |
| Tailscale 能通，SSH 连接超时 | 用 `Test-NetConnection <树莓派的Tailscale地址> -Port 22` 检查端口，再核对 SSH 服务及私有网络的访问规则。 |
| SSH 返回 `Permission denied` | 已到达 SSH 认证环节。检查 `User` 是否为树莓派系统账户，以及该账户允许的认证方式。 |
| 提示主机密钥不匹配 | 暂停登录，回到树莓派本机复核指纹及目标地址，保留严格校验。 |

需要传文件或执行单条命令时，把第一部分示例中的 `pi-lan` 换成 `pi-vpn` 即可。项目里的双击连接脚本也是把选地址、核对主机身份和调用 `ssh` 这几步封装起来，密码仍由使用者在终端输入。

# 在树莓派上配置 USB 摄像头和录音设备

项目用的是 USB 摄像头和亚博（YAHBOOM）AI 大模型语音交互模块。摄像头通过 Linux 的视频接口 **V4L2** 提供画面，语音模块通过音频接口 **ALSA** 录音和播放。下面先让系统找到设备，再分别拍一张照片、录一段声音，检查实际效果。

按前文用 `ssh pi-lan` 或 `ssh pi-vpn` 登录。除特别标明的 PowerShell 命令外，下面的命令都在**树莓派终端**中执行。

## 一、连接设备，确认树莓派能识别它们

### 1. 检查 USB 连接

把摄像头插入树莓派的 USB 接口，用支持数据传输的 USB 线把语音模块的 Type-C 接口接到树莓派。可以先接摄像头，再接语音模块，每接入一个设备就执行一次下面的命令，比较新增了哪些条目。

```bash
lsusb
lsusb -t
```

`lsusb` 列出 USB 设备，`lsusb -t` 可以查看各接口加载的驱动。项目中摄像头由 `uvcvideo` 驱动，USB 声卡由 `snd-usb-audio` 驱动。复检时还出现了 CH340 串口，录音和回放直接使用声卡，无需设置串口波特率。

### 2. 找到程序实际使用的接口

```bash
v4l2-ctl --list-devices
arecord -l
aplay -l
```

如果提示找不到这些命令，可以用 `sudo apt update` 和 `sudo apt install usbutils v4l-utils alsa-utils` 安装检查工具。

如果能列出设备，打开时却提示 `Permission denied`，可运行 `id -nG` 查看当前账户的用户组，再用 `ls -l /dev/video0 /dev/snd/` 核对设备权限。项目中使用的账户已有 `video` 和 `audio` 组权限。

| 要做的事 | 在输出中找什么 | 项目当时的结果 |
| --- | --- | --- |
| 读取画面 | 在摄像头名称下找视频节点 | `/dev/video0` 可采集画面 |
| 录音 | 在 `arecord -l` 中找 USB 声卡 | `USB PnP Audio Device`，声卡 2，设备 0 |
| 播放 | 在 `aplay -l` 中找 USB 声卡 | 同一张 USB 声卡，设备 0 |

第一次检查时，系统只列出了 HDMI 音频，`arecord -l` 没有列出录音设备。复查连接后才看到了 USB 声卡。遇到这种情况，先检查数据线和接口，再对照插拔前后的设备列表。模块亮灯只能说明有供电，还要确认系统能找到录音接口。

## 二、配置 USB 摄像头，读取一帧画面

### 1. 选择视频节点和采集格式

同一台摄像头可能同时出现 `/dev/video0` 和 `/dev/video1`。先查看候选节点的能力和支持的格式，选择具有 `Video Capture` 能力、能列出图像格式的节点。

```bash
v4l2-ctl -d /dev/video0 --all
v4l2-ctl -d /dev/video0 --list-formats-ext
ls -l /dev/v4l/by-id/
```

项目中，`rpicam-hello --list-cameras` 曾提示 `No cameras available`，但 V4L2 能列出这台 USB 摄像头，后来也成功读到了画面。检查 USB 摄像头时，可以继续用上面的命令判断。设备编号在重新插拔后可能改变，长期使用时可选用 `/dev/v4l/by-id/` 中指向采集节点的稳定路径。

这台摄像头支持 `YUYV` 和 `MJPG`。项目选用 **MJPG、640 × 480、30 帧/秒**。MJPG 会把每一帧压缩为 JPEG，通常能减少 USB 传输的数据量。

### 2. 用 OpenCV 试拍一张照片

项目为摄像头测试单独创建了 Python 虚拟环境，安装不依赖图形窗口的 OpenCV。下面用一个独立目录演示，已配好环境时可以直接激活原有环境。

```bash
mkdir -p ~/camera-test
cd ~/camera-test
python3 -m venv .venv
source .venv/bin/activate
python -m pip install opencv-python-headless
```

如果创建虚拟环境时提示缺少 `venv`，先执行 `sudo apt install python3-venv`，再从创建环境那一步继续。

下面把项目中的取帧步骤简化成一次拍照。将整段复制到刚才的终端执行。如果你的采集节点不同，先替换 `/dev/video0`。照片会写入当前目录的 `snapshot.jpg`，再次执行会覆盖同名照片。

```bash
python - <<'PY'
import cv2

camera = cv2.VideoCapture("/dev/video0", cv2.CAP_V4L2)
try:
    if not camera.isOpened():
        raise RuntimeError("无法打开摄像头，请检查视频节点、访问权限和占用情况")
    camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    camera.set(cv2.CAP_PROP_FPS, 30)
    ok, frame = camera.read()
    if not ok or frame is None:
        raise RuntimeError("摄像头已打开，但没有读到画面")
    if not cv2.imwrite("snapshot.jpg", frame):
        raise RuntimeError("照片保存失败，请检查目录权限和剩余空间")
    print("已保存 snapshot.jpg，实际宽高为", frame.shape[1], frame.shape[0])
finally:
    camera.release()
PY
```

拍照后，在电脑上另开一个 PowerShell 窗口，按前文的方法把照片取回并打开检查。跨网络时把 `pi-lan` 换成 `pi-vpn`。

```powershell
scp pi-lan:camera-test/snapshot.jpg ./snapshot.jpg
```

### 3. 从单张照片到实时预览

项目中的实时程序会反复读取画面，把处理后的图像编码成 JPEG，供电脑浏览器查看。预览服务只监听树莓派本机，电脑通过 SSH 端口转发访问它。测试结束时，要在启动程序的终端按 `Ctrl+C` 释放摄像头。只关掉浏览器页面，程序还会继续运行。

**设置 30 帧/秒，为什么实际处理速度只有约 8 帧/秒？** 前者是向摄像头请求的采集帧率。项目后续的实时测试还要缩放画面、运行模型、绘制结果并编码 JPEG。整套程序在约 214.5 秒内处理了 1,784 帧，读取失败 0 次，平均约 8.32 帧/秒。这个速度包含上述处理时间，未计入网络传输和浏览器显示时间。

## 三、配置 USB 声卡，录音并回放

### 1. 指定麦克风和播放设备

项目复检时，USB 声卡在录音和播放列表中的编号都是 2，声卡 ID 是 `Device`，设备号是 0。编号可能随插拔顺序变化，所以命令使用 `plughw:CARD=Device,DEV=0`，按声卡 ID 和设备号选择接口。换用其他声卡时，请根据第一节的列表替换 `Device` 和 `0`。

先查看采集和播放开关。下面的命令只读取混音器状态。

```bash
amixer -c Device scontents
```

查看麦克风对应的 `Capture` 是否开启，以及扬声器对应的 `Playback` 是否静音。不同声卡显示的控件名称可能不同。

### 2. 录制 10 秒，再用同一张声卡播放

在树莓派终端执行下面的命令。录音开始后，对着模块的麦克风说几次“测试”，观察音量条是否随说话变化。

```bash
mkdir -p ~/audio-test
cd ~/audio-test
audio_file="test-$(date +%Y%m%d-%H%M%S).wav"
arecord -D plughw:CARD=Device,DEV=0 -t wav -f S16_LE -r 48000 -c 2 -d 10 -V stereo "$audio_file"
aplay -D plughw:CARD=Device,DEV=0 "$audio_file"
```

| 参数 | 含义 |
| --- | --- |
| `-D` | 选择录音或播放设备，避免声音被送到 HDMI 输出 |
| `-t wav -f S16_LE` | 保存为 WAV 文件，每个采样值使用 16 位有符号小端整数 |
| `-r 48000 -c 2` | 采用双声道录音，每个声道每秒采样 48,000 次 |
| `-d 10 -V stereo` | 录制 10 秒，并分别显示左右声道的音量条 |

**使用 SSH 时，声音从哪里播放？** `aplay` 在树莓派上运行，声音从所选 USB 声卡连接的扬声器播放。电脑的 SSH 窗口只显示命令输出。人在异地时，可以用 `echo "$audio_file"` 查看文件名，再用前文的 `scp` 方法把录音取回电脑试听。

### 3. 回放时听不到声音怎么办

项目第一次录了 5 秒，回放时没听到声音。检查发现录音信号很弱，扬声器没有静音，麦克风采集也已开启。后来按相同音频格式重新录了 10 秒，回放时能听到测试词。期间没有调整混音器音量，无法据此确定第一次无声的原因。

| 可能遇到的问题 | 下一步检查 |
| --- | --- |
| 说话时音量条几乎不动 | 核对 `arecord -l` 中的输入设备，检查麦克风采集开关、录音增益和说话距离。 |
| 音量条有变化，但回放无声 | 核对 `aplay -l` 中的输出设备、扬声器连接和静音状态。把 WAV 文件复制到电脑试听，有助于区分录音和播放问题。 |
| 重启后提示找不到设备 | 重新查看声卡 ID 和设备号，按当前结果更新 `-D` 后的参数。 |

能听清测试词，就验证了麦克风采集和扬声器回放。语音转文字、唤醒词识别还需要另外测试。
