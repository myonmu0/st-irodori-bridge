
# st-irodori-bridge
This bridge is intend to be used with [SillyTavern-IrodoriTTS](https://github.com/myonmu0/SillyTavern-IrodoriTTS).<br />
Supports Irodori-TTS v4 and v5.

## How to run

```
# Install Irodori-TTS version v4 or v5 as mention in SillyTavern-IrodoriTTS README.

# Go to home directory
cd

# Install this bridge
git clone https://github.com/myonmu0/st-irodori-bridge

# Prepare
cd /home/user/Irodori-TTS
. .venv/bin/activate
cd /home/user/st-irodori-bridge

# Run as V5（listening on 127.0.0.1:9040）
python3 ./st-irodori-bridge.py --irodori-dir /home/user/Irodori-TTS --host 127.0.0.1 --port 9040

# Run as V4
python3 ./st-irodori-bridge.py --irodori-dir /home/user/Irodori-TTS --host 127.0.0.1 --port 9040 --v4
```
- Add --bf16, --quant int8 or --quant int4 to lower the VRAM usage.

## Security note
- This bridge don't have authentication, so DON'T expose this bridge to external network which anyone can access. If you want to run in Vastai/Runpod don't open a port instead use SSH Tunnel so only you can access.

