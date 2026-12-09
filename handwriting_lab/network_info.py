"""列出物理网卡的局域网地址，排除代理与虚拟网卡。"""
import ipaddress
import json
import os
import re
import subprocess
import time
from urllib.parse import quote

_cached = None
_cached_at = 0


def physical_addresses():
    global _cached, _cached_at
    if _cached is not None and time.monotonic() - _cached_at < 15:
        return _cached
    found = []
    if os.name == "nt":
        script = "[Console]::OutputEncoding=[System.Text.Encoding]::UTF8; @(Get-NetAdapter -Physical | Where-Object Status -eq 'Up' | ForEach-Object { Get-NetIPAddress -InterfaceIndex $_.ifIndex -AddressFamily IPv4 -ErrorAction SilentlyContinue | Select-Object IPAddress,InterfaceAlias }) | ConvertTo-Json -Compress"
        try:
            result = subprocess.run(["powershell.exe", "-NoProfile", "-Command", script], capture_output=True,
                                    timeout=8, creationflags=subprocess.CREATE_NO_WINDOW)
            value = json.loads(result.stdout.decode("utf-8-sig").strip() or "[]")
            for adapter in value if isinstance(value, list) else [value]:
                found.append({"name": adapter["InterfaceAlias"], "ip": adapter["IPAddress"]})
        except (OSError, ValueError, subprocess.SubprocessError, KeyError):
            pass
    if not found:
        import psutil
        states = psutil.net_if_stats()
        for name, addresses in psutil.net_if_addrs().items():
            if not states.get(name) or not states[name].isup:
                continue
            if re.search(r"virtual|vEthernet|tailscale|singbox|loopback|vmware|vpn|tap|tun|docker|wsl|虚拟", name, re.I):
                continue
            for address in addresses:
                try:
                    ip = ipaddress.ip_address(address.address)
                except ValueError:
                    continue
                if ip.version == 4 and not ip.is_loopback and not ip.is_link_local:
                    found.append({"name": name, "ip": str(ip)})
    found = [entry for entry in found if not ipaddress.ip_address(entry["ip"]).is_link_local]
    unique = {entry["ip"]: entry for entry in found}
    _cached = sorted(unique.values(), key=lambda entry: (not bool(re.search(r"wlan|wi.?fi|无线", entry["name"], re.I)), entry["name"]))
    _cached_at = time.monotonic()
    return _cached


def network_payload(room_id, port):
    local = f"http://127.0.0.1:{port}/?room={room_id}"
    addresses = []
    for entry in physical_addresses():
        url = f"http://{entry['ip']}:{port}/?room={room_id}"
        addresses.append({**entry, "url": url, "display_url": url + "&view=display",
                          "qr_url": "/api/qr?url=" + quote(url, safe="")})
    return {"room_id": room_id, "local_url": local, "addresses": addresses}
