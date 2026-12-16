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
