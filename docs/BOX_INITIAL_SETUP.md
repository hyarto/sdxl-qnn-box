# Snapdragon 8 Gen 3 盒子新机初始化（Setup）指导书

本指导书用于将全新开箱的 Snapdragon 8 Gen 3 盒子（`pineapple`，QTI Linux Robotics Debug 镜像）通过 USB ADB 完成基础网络（独立 MAC + 持久化 DHCP）与 SSHD（保活 + 密码/密钥登录）初始化，使其接入局域网并可随时 SSH 远程管理。

> 本步骤**仅完成基础系统联网与 SSH 初始化**，不包含 Harbor Box / NPU 推理服务部署。

---

## 1. 系统特点与三大必避坑点

在操作前，先了解这套镜像的底层特性（已实测确认）：

1. **文件系统分区与持久化机制**
   - 根分区 `/`（`/dev/sda6`）为**只读（`ro`）**，因此 `/home/root/.ssh/authorized_keys` 无法直接写入。
   - `/etc` 与 `/data` 均通过 `overlayfs` 挂载到 `/overlay`（`rw`），**修改 `/etc/` 与 `/data/` 下的文件重启后自动持久化**。
2. **固定 MAC 冲突（多台同局域网必炸）**
   - 板载 Realtek `r8169` 网卡无 EEPROM MAC，内核启动时先随机生成，随后 `/etc/initscripts/init_qti_display` 会硬编码执行：
     ```sh
     /sbin/ifconfig eth0 172.16.25.125 netmask 255.255.255.0 hw ether "ec:71:db:e1:03:16"
     ```
   - 所有同批次盒子默认共享同一个 MAC `ec:71:db:e1:03:16`！如果局域网里已有其他同款盒子，必须按设备序列号分配**唯一 MAC**，否则会引发交换机 MAC 漂移、DHCP 分配同 IP、IPv6 DAD 失败，把旧盒子顶掉线。
3. **`ip_client` 干扰 DHCP**
   - `/etc/initscripts/init_qti_display` 默认在后台启动 `/data/qcs8625_app/ip_client eth0`。该程序内部包含 `killall -9 udhcpc` 和 `ifconfig eth0 ...`，会杀掉自定义 DHCP 进程或覆写 IP，必须注释禁用并 kill 掉。
4. **`/etc` overlay 晚于 systemd 初始扫描（新 `.service` 冷启动不自启）**
   - `/lib/systemd/system/etc.mount` 是在 `systemd`（PID 1）读完底层只读 `/etc/systemd/system/multi-user.target.wants/` 之后才挂载 overlay 的。因此新增的自定义 `.service` 仅靠 `systemctl enable` 在冷重启后**不会自动拉起**；必须在底层已启用的 `/etc/initscripts/init_qti_display` 的 `start)` 中追加：
     ```sh
     env -u LD_LIBRARY_PATH systemctl daemon-reload
     env -u LD_LIBRARY_PATH systemctl start --no-block <your-services...>
     ```
     （注意必须 `env -u LD_LIBRARY_PATH`，避免脚本里的 `/data/qcs8625_app` 路径干扰系统 `libc.so.6`。）

---

## 2. 前置准备

1. 盒子通电，**插好网线（`eth0`）**，用 USB 数据线连接到宿主机（Windows）。
2. 在 Windows PowerShell 确认 ADB 已识别到设备：
   ```powershell
   adb devices
   # 示例输出：
   # 73d63f75        device
   ```
3. 通过 ADB 修改 `root` 密码（如尚未设置）：
   ```powershell
   adb -s <SERIAL> shell passwd root
   # 统一密码示例：<YOUR_ROOT_PASSWORD>
   ```

---

## 3. 一键初始化脚本（Windows PowerShell，推荐）

直接修改 `$Serial`（若仅连了一台设备可保持自动检测）和 `$PubKeyPath`，在 PowerShell 中整段粘贴运行即可完成全部配置：

```powershell
# ===== 按需修改参数 =====
$Serial     = ""  # 留空自动取第一台 adb 设备；多台连接时必填，如 "73d63f75"
$PubKeyPath = "$HOME\.ssh\agent-lab-ed25519.pub"  # 本机 SSH 公钥路径（不存在则跳过）
# =======================

if (-not $Serial) {
    $Serial = (adb devices | Select-String '\tdevice$' | Select-Object -First 1).ToString().Split("`t")[0].Trim()
}
if (-not $Serial) { throw "未检测到 ADB 设备，请检查 USB 连接。" }

# 1. 基于设备序列号生成唯一本地管理单播 MAC：02:<s0s1>:<s2s3>:<s4s5>:<s6s7>:01
$hex = ($Serial.ToLower() -replace '[^0-9a-f]', '').PadRight(8, '0').Substring(0, 8)
$Mac = "02:{0}:{1}:{2}:{3}:01" -f $hex.Substring(0,2), $hex.Substring(2,2), $hex.Substring(4,2), $hex.Substring(6,2)
$DhcpHost = "pineapple-$Serial"
$PubKey = if (Test-Path $PubKeyPath) { (Get-Content -Raw $PubKeyPath).Trim() } else { "" }

Write-Host "Target ADB Serial : $Serial"
Write-Host "Assigned eth0 MAC : $Mac"
Write-Host "DHCP Hostname     : $DhcpHost"

$remoteScript = @"
set -e

echo "=== [1/4] 备份并修改 init_qti_display（独立 MAC + 禁用 ip_client） ==="
cp -n /etc/initscripts/init_qti_display /etc/initscripts/init_qti_display.bak
sed -i 's|/sbin/ifconfig eth0 172\.16\.25\.125 netmask 255\.255\.255\.0 hw ether "ec:71:db:e1:03:16"|/sbin/ifconfig eth0 down \&\& /sbin/ifconfig eth0 hw ether "$Mac" up|' /etc/initscripts/init_qti_display
sed -i 's|^\([[:space:]]*\)/data/qcs8625_app/ip_client eth0|\1#/data/qcs8625_app/ip_client eth0|' /etc/initscripts/init_qti_display

echo "=== [2/4] 立即应用新 MAC 并停止 ip_client ==="
killall ip_client 2>/dev/null || true
ip link set dev eth0 down
ip addr flush dev eth0
ip link set dev eth0 address $Mac
ip link set dev eth0 up

echo "=== [3/4] 创建并启用持久化 eth0-dhcp.service ==="
cat <<'EOF' > /etc/systemd/system/eth0-dhcp.service
[Unit]
Description=Persistent DHCP client for eth0
After=network-pre.target init_display.service
Wants=network.target

[Service]
Type=simple
ExecStartPre=/sbin/ip link set dev eth0 up
ExecStart=/sbin/udhcpc -i eth0 -f -S -x hostname:$DhcpHost -p /var/run/udhcpc-eth0.pid
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable eth0-dhcp.service
systemctl restart eth0-dhcp.service

echo "=== [4/4] 配置 sshd_config、持久化公钥与 sshd.socket 保活 ==="
cp -n /etc/ssh/sshd_config /etc/ssh/sshd_config.bak
mkdir -p /etc/ssh /var/run/sshd

if [ -n "$PubKey" ]; then
    echo '$PubKey' > /etc/ssh/authorized_keys
    chmod 600 /etc/ssh/authorized_keys
    chown root:root /etc/ssh/authorized_keys
    grep -q '^AuthorizedKeysFile /etc/ssh/authorized_keys' /etc/ssh/sshd_config || echo 'AuthorizedKeysFile /etc/ssh/authorized_keys .ssh/authorized_keys' >> /etc/ssh/sshd_config
    grep -q '^PubkeyAuthentication yes' /etc/ssh/sshd_config || echo 'PubkeyAuthentication yes' >> /etc/ssh/sshd_config
fi

grep -q '^PermitRootLogin yes' /etc/ssh/sshd_config || echo 'PermitRootLogin yes' >> /etc/ssh/sshd_config
grep -q '^PasswordAuthentication yes' /etc/ssh/sshd_config || echo 'PasswordAuthentication yes' >> /etc/ssh/sshd_config
grep -q '^UseDNS no' /etc/ssh/sshd_config || echo 'UseDNS no' >> /etc/ssh/sshd_config

/usr/sbin/sshd -t
systemctl enable sshd.socket
systemctl start sshd.socket

echo "=== 等待 DHCP 租约（5s） ==="
sleep 5
echo "--- eth0 ---"
ip addr show eth0
echo "--- route ---"
ip route
echo "--- resolv.conf ---"
cat /etc/resolv.conf 2>/dev/null || true
echo "--- services ---"
systemctl is-active eth0-dhcp.service sshd.socket
"@

$remoteScript | adb -s $Serial shell "tr -d '\r' | sh"
```

---

## 4. 配置细节说明

### 4.1 为什么用 `eth0-dhcp.service` 跑 `udhcpc -f`？
- 系统自带 `/sbin/udhcpc` 及 `/usr/share/udhcpc/default.script`（调用 `/etc/udhcpc.d/50default`），会自动配置 IP、默认路由与 `/etc/resolv.conf`。
- 加上 `-f` 参数让 `udhcpc` 在前台运行，交由 `systemd` 托管并设置 `Restart=always`、`RestartSec=5`，即使进程异常退出或网线插拔也能自动拉起并续租。
- `After=network-pre.target init_display.service` 确保在 `init_qti_display` 设好新 MAC 之后再发起 DHCP 请求。

### 4.2 为什么 `sshd` 使用 `sshd.socket` 保活？
- 该系统默认采用 systemd Socket Activation：
  - `/lib/systemd/system/sshd.socket`：`ListenStream=22`、`Accept=yes`，由 PID 1（`systemd`）直接持有 22 端口，只要系统活着端口就永远在监听。
  - `/lib/systemd/system/sshd@.service`：每个 SSH 连接独立拉起 `sshd -i`，单个连接崩溃不影响其他连接或监听。
- `/etc/ssh/sshd_config` 默认已配置 `ClientAliveInterval 15` 与 `ClientAliveCountMax 4`，能及时清理僵尸连接并保持 NAT/防火墙长连接活跃。

### 4.3 为什么公钥放在 `/etc/ssh/authorized_keys`？
- 因为 `/` 是只读的（`/home/root` 不可写），而 `/etc` 挂载在可写 overlay 上。在 `sshd_config` 中追加 `AuthorizedKeysFile /etc/ssh/authorized_keys .ssh/authorized_keys` 即可实现重启不丢失的免密登录，同时保留密码登录作为兜底。

---

## 5. 验收与排障

### 5.1 验收清单
假设输出中分配到的 IP 为 `<BOX_IP>`（例如 `192.168.124.15`）：

```powershell
# 1. 验证密钥免密 SSH 登录 + 网关/同网段其他盒子连通性
ssh -o StrictHostKeyChecking=accept-new -i C:\Users\075525493\.ssh\agent-lab-ed25519 root@<BOX_IP> "hostname; ip -4 addr show eth0; ping -c 2 192.168.124.1; ping -c 2 192.168.124.9"

# 2. 验证密码登录（按提示输入 root 密码）
ssh -o PubkeyAuthentication=no root@<BOX_IP> "echo password_ok"

# 3. （可选）重启验证持久化
adb -s <SERIAL> reboot
# 等待约 30~45 秒后再次执行上面的 ssh 命令，确认 MAC、IP、sshd 全部自动恢复
```

### 5.2 常见问题排障
- **现象：获取不到 IP（`ip addr show eth0` 无 `inet`）**
  - 检查网线链路：`adb -s <SERIAL> shell "ip link show eth0; dmesg | grep -i r8169 | tail -n 10"`，确认出现 `LOWER_UP` / `Link is Up`。
  - 查看 DHCP 日志：`adb -s <SERIAL> shell "journalctl -u eth0-dhcp.service -n 30 --no-pager"`。
- **现象：能 ping 通但和已有盒子互相断流**
  - 在 Windows 上运行 `arp -a`，检查是否有两个 IP 对应了同一个 MAC，或新盒子仍在使用 `ec-71-db-e1-03-16`。确认 `/etc/initscripts/init_qti_display` 里的 `sed` 替换是否命中。
- **现象：需要回滚到出厂网络配置**
  ```sh
  systemctl disable --now eth0-dhcp.service
  rm -f /etc/systemd/system/eth0-dhcp.service
  cp /etc/initscripts/init_qti_display.bak /etc/initscripts/init_qti_display
  cp /etc/ssh/sshd_config.bak /etc/ssh/sshd_config
  reboot
  ```

---

## 6. 已初始化设备台账

| 盒子编号 | ADB 序列号 | `eth0` MAC 地址 | 当前局域网 IP | 用途 / 备注 |
|---|---|---|---|---|
| Box #1 | （首台） | `ec:71:db:e1:03:16`（出厂默认） | `192.168.124.9` | 已部署 `harbor-llama.service`（端口 `18080`） |
| Box #2 | `73d63f75` | `02:73:d6:3f:75:01` | `192.168.124.15` | 已禁用出厂 `router`/`netserver`；运行 `embeddinggemma2-llama.service` + `embeddinggemma2-proxy.service`（`:18080`，`MEM_THRESHOLD_MB=1200`，HTP0 多模态 embedding）+ `sdxl-clip.service`（`:18082`，CPU-only SDXL CLIP-L/G 编码节点） |
| Box #3 | `6eac8630` | `02:6e:ac:86:30:01` | `192.168.124.16` | 已禁用出厂 `router`/`netserver`；运行 `sdxl-npu.service`（`:18081`，常驻 `NO_CLIP`，支持 `dmd2_sdxl_4step_1024` / `intorealismUltra_v10` 热切换）+ `sdxl-proxy.service`（`:18080`，管理控制台 `/`、`/docs` OpenAPI、双机监控与 tik-tok 异步代理；详见 [SDXL_API_DOCS.md](file:///d:/aidatabox/SDXL_API_DOCS.md)） |
| Box #4 | `269177f6` | `02:26:91:77:f6:01`（`wlan0`） | `192.168.124.17` | 早期硬件版本（11 GB RAM，PCIe RC0 为 WCN7850 Wi-Fi 无板载 `eth0`）；已配 `wlan0-wpa.service`（`Leico_5G`）+ `wlan0-dhcp.service` + `sshd.socket`（经 `init_qti_display` `daemon-reload` 拉起，冷重启实测 40s 自动恢复），并禁用出厂 `ip_client`/`router`/`netserver` |
