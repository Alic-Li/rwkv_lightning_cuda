# Radeon Pro W7900 fan control on Linux

[简体中文](w7900-fan-control.zh-CN.md) · [HIP documentation](../README.md)

This guide covers a Radeon Pro W7900 (Navi 31, PCI `1002:7448`) on Arch Linux. The systemd service reads GPU junction temperature every two seconds. It sets minimum PWM to 100% at 70°C or above, drops it to 20% at 65°C or below, and retains the current policy between those thresholds. It reapplies the value after a GPU reset and requests firmware defaults on shutdown.

## Confirm the driver interface

The tested combination was `linux-zen 6.19.6.zen1-1` (running kernel `6.19.6-zen1-1-zen`), `linux-firmware-amdgpu 20260622-1` and LACT `0.10.1-1`, with `amdgpu.ppfeaturemask=0xffffffff` on the kernel command line. The card used PCI address `0000:03:00.0` and subsystem ID `1002:0e0d`.

Use your card's PCI address. Verify that `gpu_od/fan_ctrl/fan_minimum_pwm` exists and its reported `MINIMUM_PWM` range includes the desired values. The test card reported 20–100. Writing a value stages it and writing `c` commits it. The setting is a floor for the firmware's automatic fan control.

On the test system the interface disappeared with kernel `7.2.4-zen2-1-zen` and firmware `20260910-1`. It also remained absent with `6.18.51-1-lts` and that firmware. Disabling LACT and PCI runtime suspension did not restore it. The tested older kernel and firmware combination restored the interface. Direct `pwm1` writes returned `Invalid argument` on the affected setup.

## Configure LACT and check the sensor

The card's `fan_curve` reported a range of 0°C–0°C and 0%–0%, which prevented LACT from setting a regular curve. Disable LACT fan control for this GPU before starting the systemd service. Keep any unrelated settings you use.

```yaml
version: 7
daemon:
  log_level: info
  admin_group: wheel
  disable_clocks_cleanup: false
apply_settings_timer: 5
gpus:
  1002:7448-1002:0E0D-0000:03:00.0:
    fan_control_enabled: false
    performance_level: manual
    power_profile_mode_index: 0
current_profile: null
auto_switch_profiles: false
```

Confirm that `temp2_label` identifies the junction sensor for the selected device. Values are in millidegrees Celsius.

```bash
for h in /sys/bus/pci/devices/0000:03:00.0/hwmon/hwmon*; do
    cat "$h/temp2_label" "$h/temp2_input"
done
```

## Install the script and service

Save the following script as `/usr/local/sbin/w7900-fan-step`. Adjust `device` for the actual PCI address.

```bash
#!/usr/bin/env bash
set -u

device=/sys/bus/pci/devices/0000:03:00.0
control="$device/gpu_od/fan_ctrl/fan_minimum_pwm"
high_temperature=70000
low_temperature=65000
normal_pwm=20
full_pwm=100
state=unknown

log() {
    logger -t w7900-fan "$*"
}

apply_pwm() {
    local pwm=$1
    printf '%s\n' "$pwm" > "$control" || return 1
    printf 'c\n' > "$control" || return 1
    log "minimum PWM set to $pwm%"
}

restore_default() {
    if [[ -w "$control" ]]; then
        printf 'r\n' > "$control" 2>/dev/null || true
    fi
}

trap 'restore_default; exit 0' TERM INT

while true; do
    temperature=
    for candidate in "$device"/hwmon/hwmon*/temp2_input; do
        if [[ -r "$candidate" ]]; then
            temperature=$candidate
            break
        fi
    done

    if [[ -n $temperature && -w "$control" ]] && read -r temp < "$temperature"; then
        desired=
        if (( temp >= high_temperature )); then
            state=full
            desired=$full_pwm
        elif (( temp <= low_temperature )); then
            state=normal
            desired=$normal_pwm
        elif [[ $state == full ]]; then
            desired=$full_pwm
        elif [[ $state == normal ]]; then
            desired=$normal_pwm
        fi

        if [[ -n $desired ]]; then
            current=$(sed -n '2p' "$control" 2>/dev/null || true)
            if [[ $current != "$desired" ]]; then
                apply_pwm "$desired" || log "failed to set minimum PWM to $desired%"
            fi
        fi
    fi
    sleep 2
done
```

Save this unit as `/etc/systemd/system/w7900-fan-step.service`. `After=lactd.service` only orders startup. LACT's fan control still needs to be disabled.

```ini
[Unit]
Description=Radeon Pro W7900 70C full-speed fan control
After=multi-user.target lactd.service

[Service]
Type=simple
ExecStart=/usr/local/sbin/w7900-fan-step
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
```

```bash
sudo chmod 755 /usr/local/sbin/w7900-fan-step
sudo chmod 644 /etc/systemd/system/w7900-fan-step.service
sudo systemctl daemon-reload
sudo systemctl enable --now w7900-fan-step.service
```

Check startup and monitor changes.

```bash
systemctl status w7900-fan-step.service
systemctl is-enabled w7900-fan-step.service
```

```bash
journalctl -t w7900-fan -f
```

Read the temperature, configured minimum and measured speed.

```bash
device=/sys/bus/pci/devices/0000:03:00.0
hwmon=$(find "$device/hwmon" -mindepth 1 -maxdepth 1 -type d | head -n1)

cat "$hwmon/temp2_input"
cat "$device/gpu_od/fan_ctrl/fan_minimum_pwm"
cat "$hwmon/pwm1"
cat "$hwmon/fan1_input"
```

The tested card reached PWM 255 and roughly 3,745 RPM at 100%. The firmware slowed the fan gradually after the floor returned to 20%.

## Firmware rollback on the tested Arch system

If reproducing the known-good combination from your package cache, install the tested package and reboot to load it.

```bash
sudo pacman -U /var/cache/pacman/pkg/linux-firmware-amdgpu-20260622-1-any.pkg.tar.zst
```

To pin that package across upgrades, add the following under `[options]` in `/etc/pacman.conf`. Remove the pin when testing newer firmware.

```ini
# Keep the AMD GPU firmware version that retains W7900 fan control.
IgnorePkg = linux-firmware-amdgpu
```

## Adjust or remove the service

Change these script variables within the card's reported range, then restart the service.

```bash
high_temperature=70000
low_temperature=65000
normal_pwm=20
full_pwm=100
```

```bash
sudo systemctl restart w7900-fan-step.service
```

To remove the policy, stop the service so the script can reset the firmware defaults, then remove the files if desired.

```bash
sudo systemctl disable --now w7900-fan-step.service
```

```bash
sudo rm /etc/systemd/system/w7900-fan-step.service
sudo rm /usr/local/sbin/w7900-fan-step
sudo systemctl daemon-reload
```

Remove `linux-firmware-amdgpu` from `IgnorePkg` to restore firmware upgrades.

## Troubleshooting

If the setting keeps reverting while the interface is writable, check for multiple fan-control services. If the interface is missing, verify the kernel and firmware pairing.

```bash
uname -r
pacman -Q linux-zen linux-firmware-amdgpu
lspci -nnk -s 03:00.0
cat /proc/cmdline
```

```bash
device=/sys/bus/pci/devices/0000:03:00.0
ls -l "$device/gpu_od/fan_ctrl"
cat "$device/gpu_od/fan_ctrl/fan_minimum_pwm"
```

```bash
systemctl status lactd w7900-fan-step
journalctl -u lactd -u w7900-fan-step -b --no-pager
ps -eo pid,comm,args | rg -i 'lact|corectrl|fancontrol|amdgpu-fan|radeon-profile'
```

```bash
journalctl -k -b --no-pager | rg -i 'amdgpu|smu|reset|fan'
```
