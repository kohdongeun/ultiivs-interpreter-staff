# Avatar renderer

Animates the interpreter avatars while they speak and sends the result to the OBS Virtual Camera, so Zoom, Teams, YouTube Live and similar apps can show it as a webcam.

- **Lip sync:** The mouth opens with the loudness of the speech. The lower lip and jaw are pulled down, and the gap fills with a soft mouth interior. It works from a single photo, with no 3D model or face tracker.
- **Waveform:** Live audio bars next to the avatar, in the character's accent colour.
- **Overlay:** Character name, a LIVE/STANDBY indicator, the target-language label and the interpreted sentence as a subtitle.
- **Idle motion:** A slow "breathing" zoom, so the avatar never looks frozen between utterances.

Output is 1280×720 at 30 fps. Rendering runs at about 55 fps on one CPU core, so real-time output has headroom.

## Install (on the broadcasting PC)

1. Install [OBS Studio](https://obsproject.com/) and start its virtual camera once (**Start Virtual Camera**). This registers the device.
   - Linux: `sudo apt install v4l2loopback-dkms && sudo modprobe v4l2loopback devices=1 exclusive_caps=1`
2. Install [ffmpeg](https://ffmpeg.org/) and make sure it is on `PATH`.
3. Install the Python packages:

```bash
pip install -r renderer/requirements.txt
```

## Use

Run these from the repository root.

```bash
# 1) Check the animation offline: renders the greeting samples to an MP4
python -m renderer render --character female --output out/female_demo.mp4

# 2) Broadcast to the virtual camera and speak audio files
python -m renderer live --character male --audio assets/samples/male_ko.mp3 assets/samples/male_en.mp3

# 3) Live consecutive interpretation with the backend running (see backend/README.md):
#    type an utterance and press Enter; the avatar speaks the interpretation
python -m renderer live --character female --backend http://localhost:8000 --source ko --target id --domain trade
```

The avatar keeps broadcasting in STANDBY until you press Ctrl-C.

**Sound in OBS:** the renderer plays the voice on the default audio output. Capture it in OBS with *Desktop Audio* or an *Application Audio Capture* source. Use `--mute` if another app plays the audio. To send the voice into a meeting app as a microphone, route the output through a virtual audio cable (e.g. VB-Audio Cable on Windows, BlackHole on macOS).

**In OBS:** the virtual camera sends the program output. Add a *Video Capture Device* source for the camera, or crop the 1280×720 frame to the avatar card only.

## Use from Python

```python
from renderer import AvatarEngine, VirtualCameraSink

engine = AvatarEngine("female", [VirtualCameraSink()])
engine.speak(mp3_bytes, subtitle="Selamat pagi.", language="id")  # queue as many as you like
engine.run()  # blocks; call engine.stop() from another thread to end
```

## Tuning

- Mouth position: `renderer/avatars.py` (`mouth_x`, `lip_y`, `mouth_half_width`, `lip_curve`). These are pixel coordinates on the avatar PNG, so re-measure them if you replace an avatar.
- Mouth range: `max_drop` in `renderer/face.py`.
- Responsiveness: the attack and release values in `mouth_envelope()` in `renderer/audio.py`.

## Tests

```bash
python -m pytest renderer/tests
```
