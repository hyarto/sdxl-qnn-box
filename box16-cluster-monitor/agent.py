#!/usr/bin/env python3
"""
Lightweight Snapdragon 8 Gen 3 Box Telemetry Agent (cluster-agent.service).
Pure Python 3 stdlib, <12 MB RAM, <0.5% CPU.
Samples CPU, RAM, Disk, GPU (Adreno kgsl), NPU (Hexagon CDSP FastRPC active duty cycle + IRQ/s),
SoC Temperatures (NPU/CPU/GPU/DDR/Skin), Network, and active user services, then pushes JSON to .16 Hub.
"""
import glob
import json
import os
import re
import socket
import subprocess
import time
import urllib.request

HUB_URL = os.environ.get("HUB_URL", "http://192.168.124.16:18099/api/ingest")
NODE_ID = os.environ.get("NODE_ID", "").strip()
NODE_NAME = os.environ.get("NODE_NAME", "").strip()
NODE_ROLE = os.environ.get("NODE_ROLE", "").strip()
NODE_IP = os.environ.get("NODE_IP", "").strip()
INTERVAL_S = max(1.0, float(os.environ.get("INTERVAL_S", "3.0")))

IGNORED_SERVICE_PREFIXES = (
    "systemd-", "dbus", "udev", "ssh", "getty", "serial-getty", "chronyd",
    "earlyinit", "leprop", "pdmapper", "perf-hal", "reboot-daemon", "rmt_storage",
    "servicemanager", "start_cnss", "subsystem-ramdump", "time_serviced", "usbd",
    "busybox-syslog", "adbd", "gstd", "qmmf-", "wlan0-", "eth0-", "cluster-agent",
    "ModemManager", "wpa_supplicant", "bluetooth", "avahi", "irqbalance",
    "adsprpcd", "cdsprpcd", "sscrpcd", "diag-", "qrtr_ns", "tftp_server",
    "pulseaudio", "thermal-engine",
)


def detect_ip() -> str:
    if NODE_IP:
        return NODE_IP
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("192.168.124.16", 18099))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def read_cpu_stat():
    try:
        with open("/proc/stat", "r") as f:
            parts = f.readline().split()
        vals = [int(x) for x in parts[1:]]
        idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
        total = sum(vals)
        return total, idle
    except Exception:
        return 0, 0


def read_cpu_freq_mhz():
    mx = 0.0
    for p in glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq"):
        try:
            v = int(open(p).read().strip()) / 1000.0
            if v > mx:
                mx = v
        except Exception:
            pass
    return round(mx, 0)


def read_loadavg():
    try:
        parts = open("/proc/loadavg").read().split()
        return float(parts[0]), float(parts[1]), float(parts[2])
    except Exception:
        return 0.0, 0.0, 0.0


def read_uptime():
    try:
        return float(open("/proc/uptime").read().split()[0])
    except Exception:
        return 0.0


def read_mem():
    info = {}
    try:
        with open("/proc/meminfo", "r") as f:
            for ln in f:
                if ":" in ln:
                    k, v = ln.split(":", 1)
                    toks = v.strip().split()
                    if toks:
                        info[k.strip()] = int(toks[0])
    except Exception:
        pass
    total_kb = info.get("MemTotal", 0)
    avail_kb = info.get("MemAvailable", info.get("MemFree", 0))
    used_kb = max(0, total_kb - avail_kb)
    total_mb = round(total_kb / 1024.0, 1)
    used_mb = round(used_kb / 1024.0, 1)
    avail_mb = round(avail_kb / 1024.0, 1)
    pct = round(used_kb / total_kb * 100.0, 1) if total_kb > 0 else 0.0
    return total_mb, used_mb, avail_mb, pct


def read_disk(path: str):
    try:
        st = os.statvfs(path)
        total = st.f_blocks * st.f_frsize
        free = st.f_bavail * st.f_frsize
        used = max(0, total - free)
        total_gb = round(total / (1024.0 ** 3), 2)
        used_gb = round(used / (1024.0 ** 3), 2)
        pct = round(used / total * 100.0, 1) if total > 0 else 0.0
        return total_gb, used_gb, pct
    except Exception:
        return 0.0, 0.0, 0.0


def read_gpu_raw():
    pct = None
    mhz = 0.0
    max_mhz = 0.0
    busy = None
    total = None
    try:
        s = open("/sys/class/kgsl/kgsl-3d0/gpu_busy_percentage").read().strip().replace("%", "").strip()
        pct = float(s)
    except Exception:
        pass
    try:
        toks = open("/sys/class/kgsl/kgsl-3d0/gpubusy").read().split()
        if len(toks) >= 2:
            busy, total = int(toks[0]), int(toks[1])
    except Exception:
        pass
    try:
        mhz = float(open("/sys/class/kgsl/kgsl-3d0/clock_mhz").read().strip())
    except Exception:
        try:
            mhz = float(open("/sys/class/kgsl/kgsl-3d0/gpuclk").read().strip()) / 1e6
        except Exception:
            pass
    try:
        max_mhz = float(open("/sys/class/kgsl/kgsl-3d0/max_gpuclk").read().strip()) / 1e6
    except Exception:
        pass
    return pct, busy, total, round(mhz, 0), round(max_mhz, 0)


def read_cdsp_hw_util():
    """Read real hardware Hexagon HMX/HVX utilization (%) from Qualcomm sysmon_subsystem_stats."""
    try:
        with open("/sys/kernel/debug/sysmon_subsystem_stats/master_cdsp_stats", "r") as f:
            txt = f.read()
        hmx = hvx = None
        for ln in txt.splitlines():
            if "HMX utilization in percentage" in ln:
                hmx = float(ln.split("=")[-1].strip())
            elif "HVX utilization in percentage" in ln:
                hvx = float(ln.split("=")[-1].strip())
        if hmx is not None or hvx is not None:
            return min(100.0, max(hmx or 0.0, hvx or 0.0))
    except Exception:
        pass
    return None


def read_cdsp_irq():
    total = 0
    try:
        with open("/proc/interrupts", "r") as f:
            for ln in f:
                if "glink-native-cdsp" in ln:
                    toks = ln.split()
                    for t in toks[1:]:
                        if t.isdigit():
                            total += int(t)
                        else:
                            break
    except Exception:
        pass
    return total


def read_adsprpc_sessions():
    """Return dict[pid -> session_count] and human client labels for non-daemon CDSP/FastRPC users."""
    pid_sessions = {}
    try:
        base = "/sys/kernel/debug/adsprpc"
        for fn in os.listdir(base):
            if fn == "global" or fn.startswith(("adsprpcd_", "cdsprpcd_", "sscrpcd_")):
                continue
            p = os.path.join(base, fn)
            tgid = None
            cid = None
            try:
                with open(p, "r") as f:
                    for i, ln in enumerate(f):
                        if i > 12:
                            break
                        if ln.startswith("cid"):
                            cid = int(ln.split(":", 1)[1].strip())
                        elif ln.startswith("tgid ") or ln.startswith("tgid\t") or ln.startswith("tgid:"):
                            tgid = int(ln.split(":", 1)[1].strip())
            except Exception:
                continue
            if tgid and (cid is None or cid == 3):
                pid_sessions[tgid] = pid_sessions.get(tgid, 0) + 1
    except Exception:
        pass

    clients = []
    for pid, sc in sorted(pid_sessions.items()):
        name = f"pid:{pid}"
        try:
            raw = open(f"/proc/{pid}/cmdline", "rb").read().split(b"\x00")
            args = [a.decode("utf-8", "replace") for a in raw if a]
            picked = ""
            skip_next = False
            for a in args:
                if skip_next:
                    skip_next = False
                    continue
                if a in ("--library-path", "--preload", "--argv0"):
                    skip_next = True
                    continue
                if a.startswith("-"):
                    continue
                bn = os.path.basename(a)
                if bn.startswith("ld-linux") or not bn:
                    continue
                if os.path.isdir(a):
                    continue
                picked = bn
                break
            if not picked:
                picked = open(f"/proc/{pid}/comm").read().strip()
            name = f"{picked}({sc})" if sc > 1 else picked
        except Exception:
            pass
        clients.append(name)
    return pid_sessions, clients


def _read_tid_switches(task_path: str) -> int:
    total = 0
    try:
        with open(f"{task_path}/status", "r") as f:
            for ln in f:
                if ln.startswith("voluntary_ctxt_switches:") or ln.startswith("nonvoluntary_ctxt_switches:"):
                    total += int(ln.split(":", 1)[1].strip())
    except Exception:
        pass
    return total


def sample_npu_active_once(pid_sessions: dict, prev_sw: dict) -> bool:
    """
    Detect active Hexagon HTP / CDSP execution across QNN, ggml-hexagon, and FastRPC clients:
    - Any thread in fastrpc_dspsignal_wait
    - Total threads in fastrpc_* exceeding 2 * open_sessions
    - Any thread currently in fastrpc_* whose context-switch counter advanced since the previous tick
      (distinguishes active FastRPC invokes from idle reverse-RPC listener threads).
    """
    if not pid_sessions:
        prev_sw.clear()
        return False
    active = False
    alive_keys = set()
    for pid, sc in pid_sessions.items():
        fastrpc_cnt = 0
        try:
            task_dir = f"/proc/{pid}/task"
            for tid in os.listdir(task_dir):
                tpath = f"{task_dir}/{tid}"
                try:
                    w = open(f"{tpath}/wchan").read().strip()
                    if "fastrpc" in w:
                        fastrpc_cnt += 1
                        key = (pid, tid)
                        alive_keys.add(key)
                        sw = _read_tid_switches(tpath)
                        old = prev_sw.get(key)
                        prev_sw[key] = sw
                        if "dspsignal" in w:
                            active = True
                        elif old is not None and sw > old:
                            active = True
                except Exception:
                    pass
        except Exception:
            continue
        if fastrpc_cnt > 2 * sc:
            active = True
    for k in list(prev_sw.keys()):
        if k not in alive_keys:
            prev_sw.pop(k, None)
    return active


def discover_thermal_zones():
    zones = []
    for z in glob.glob("/sys/class/thermal/thermal_zone*"):
        try:
            zt = open(os.path.join(z, "type")).read().strip().lower()
            tp = os.path.join(z, "temp")
            if os.path.isfile(tp):
                zones.append((zt, tp))
        except Exception:
            pass
    return zones


def read_temps(zones):
    cpu_max = None
    npu_max = None
    gpu_max = None
    ddr_max = None
    skin_max = None
    for zt, tp in zones:
        try:
            raw = int(open(tp).read().strip())
            c = raw / 1000.0 if abs(raw) > 200 else float(raw)
        except Exception:
            continue
        if c <= 0.0 or c > 125.0:
            continue
        if zt.startswith("nsp"):
            npu_max = c if (npu_max is None or c > npu_max) else npu_max
        elif zt.startswith("cpu"):
            cpu_max = c if (cpu_max is None or c > cpu_max) else cpu_max
        elif zt.startswith("gpu"):
            gpu_max = c if (gpu_max is None or c > gpu_max) else gpu_max
        elif zt == "ddr" or zt.startswith("ddr"):
            ddr_max = c if (ddr_max is None or c > ddr_max) else ddr_max
        elif zt in ("skin-msm-therm", "xo-therm", "quiet-therm"):
            skin_max = c if (skin_max is None or c > skin_max) else skin_max

    vals = [v for v in (cpu_max, npu_max, gpu_max, ddr_max) if v is not None]
    soc_max = max(vals) if vals else None
    r = lambda x: round(x, 1) if x is not None else None
    return {
        "cpu": r(cpu_max),
        "npu": r(npu_max),
        "gpu": r(gpu_max),
        "ddr": r(ddr_max),
        "skin": r(skin_max),
        "max": r(soc_max),
    }


def read_net_bytes():
    rx = 0
    tx = 0
    try:
        with open("/proc/net/dev", "r") as f:
            for ln in f.readlines()[2:]:
                if ":" not in ln:
                    continue
                iface, rest = ln.split(":", 1)
                iface = iface.strip()
                if iface.startswith(("eth", "en", "wlan")):
                    toks = rest.split()
                    if len(toks) >= 9:
                        rx += int(toks[0])
                        tx += int(toks[8])
    except Exception:
        pass
    return rx, tx


def read_services():
    svcs = []
    try:
        out = subprocess.check_output(
            ["systemctl", "list-units", "--type=service", "--state=running", "--no-legend", "--no-pager"],
            timeout=3,
            stderr=subprocess.DEVNULL,
        ).decode("utf-8", "replace")
        for ln in out.splitlines():
            toks = ln.split()
            if not toks:
                continue
            name = toks[0]
            if name.endswith(".service"):
                name = name[:-8]
            if any(name.startswith(p) for p in IGNORED_SERVICE_PREFIXES):
                continue
            svcs.append(name)
    except Exception:
        pass
    return svcs[:12]


def post_payload(payload: dict):
    data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    req = urllib.request.Request(
        HUB_URL,
        data=data,
        headers={"Content-Type": "application/json", "User-Agent": "cluster-agent/1.0"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=2.5) as r:
        r.read()


def main():
    ip = detect_ip()
    node_id = NODE_ID or ("box-" + ip.split(".")[-1])
    node_name = NODE_NAME or f"Box (.{ip.split('.')[-1]})"
    node_role = NODE_ROLE or "8 Gen 3 Node"

    zones = discover_thermal_zones()
    prev_cpu = read_cpu_stat()
    prev_net = read_net_bytes()
    prev_irq = read_cdsp_irq()
    prev_ts = time.monotonic()

    cached_services = read_services()
    last_svc_ts = time.monotonic()
    last_err_log = 0.0
    prev_fastrpc_sw = {}

    sub_steps = max(5, int(round(INTERVAL_S / 0.15)))
    sub_sleep = INTERVAL_S / sub_steps

    print(f"[cluster-agent] started id={node_id} ip={ip} hub={HUB_URL} interval={INTERVAL_S}s zones={len(zones)}", flush=True)

    while True:
        pid_sessions, npu_clients = read_adsprpc_sessions()
        active_hits = 0
        npu_hw_samples = []
        gpu_pct_samples = []
        gpu_mhz = 0.0
        gpu_max_mhz = 0.0

        for _ in range(sub_steps):
            hw_u = read_cdsp_hw_util()
            if hw_u is not None:
                npu_hw_samples.append(hw_u)
            elif sample_npu_active_once(pid_sessions, prev_fastrpc_sw):
                active_hits += 1
            gp, gb, gt, gm, gmax = read_gpu_raw()
            if gp is not None:
                gpu_pct_samples.append(gp)
            elif gb is not None and gt and gt > 0:
                gpu_pct_samples.append(min(100.0, gb / gt * 100.0))
            gpu_mhz = gm
            gpu_max_mhz = gmax
            time.sleep(sub_sleep)

        now_mono = time.monotonic()
        dt = max(0.2, now_mono - prev_ts)

        cur_cpu = read_cpu_stat()
        d_tot = cur_cpu[0] - prev_cpu[0]
        d_idle = cur_cpu[1] - prev_cpu[1]
        cpu_pct = round(max(0.0, min(100.0, (1.0 - d_idle / d_tot) * 100.0)), 1) if d_tot > 0 else 0.0
        prev_cpu = cur_cpu

        cur_net = read_net_bytes()
        rx_kbps = round(max(0, cur_net[0] - prev_net[0]) / dt / 1024.0, 1)
        tx_kbps = round(max(0, cur_net[1] - prev_net[1]) / dt / 1024.0, 1)
        prev_net = cur_net

        cur_irq = read_cdsp_irq()
        npu_irq_rate = round(max(0, cur_irq - prev_irq) / dt, 2)
        prev_irq = cur_irq
        prev_ts = now_mono

        npu_pct = round(sum(npu_hw_samples) / len(npu_hw_samples), 1) if npu_hw_samples else round(active_hits / sub_steps * 100.0, 1)
        gpu_pct = round(sum(gpu_pct_samples) / len(gpu_pct_samples), 1) if gpu_pct_samples else 0.0

        ram_total_mb, ram_used_mb, ram_avail_mb, ram_pct = read_mem()
        data_total_gb, data_used_gb, data_pct = read_disk("/data")
        _, _, root_pct = read_disk("/")
        l1, l5, l15 = read_loadavg()
        temps = read_temps(zones)

        if now_mono - last_svc_ts >= 15.0:
            cached_services = read_services()
            last_svc_ts = now_mono

        payload = {
            "node_id": node_id,
            "node_name": node_name,
            "node_role": node_role,
            "ip": ip,
            "ts": time.time(),
            "uptime_s": round(read_uptime(), 1),
            "cpu_pct": cpu_pct,
            "cpu_freq_mhz": read_cpu_freq_mhz(),
            "load1": l1,
            "load5": l5,
            "ram_total_mb": ram_total_mb,
            "ram_used_mb": ram_used_mb,
            "ram_avail_mb": ram_avail_mb,
            "ram_pct": ram_pct,
            "disk_data_total_gb": data_total_gb,
            "disk_data_used_gb": data_used_gb,
            "disk_data_pct": data_pct,
            "disk_root_pct": root_pct,
            "gpu_pct": gpu_pct,
            "gpu_mhz": gpu_mhz,
            "gpu_max_mhz": gpu_max_mhz,
            "npu_pct": npu_pct,
            "npu_irq_rate": npu_irq_rate,
            "npu_sessions": sum(pid_sessions.values()),
            "npu_clients": npu_clients,
            "temp_cpu_c": temps["cpu"],
            "temp_npu_c": temps["npu"],
            "temp_gpu_c": temps["gpu"],
            "temp_ddr_c": temps["ddr"],
            "temp_skin_c": temps["skin"],
            "temp_max_c": temps["max"],
            "net_rx_kbps": rx_kbps,
            "net_tx_kbps": tx_kbps,
            "services": cached_services,
        }

        try:
            post_payload(payload)
        except Exception as e:
            if now_mono - last_err_log >= 60.0:
                print(f"[cluster-agent] push failed ({HUB_URL}): {e}", flush=True)
                last_err_log = now_mono


if __name__ == "__main__":
    main()
