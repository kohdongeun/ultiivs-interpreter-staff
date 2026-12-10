"""Joins Zoom (web client) or Google Meet with Playwright using a dedicated Chrome profile.

The media bridge script is injected before page scripts run, so the meeting
sees the avatar as its camera and the interpreter voice as its microphone.
Meeting UIs change often; the selectors below try several known variants and
every step reports progress through ``on_status``.
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Awaitable, Callable
from urllib.parse import parse_qs, urlparse

from . import config

BRIDGE_JS = Path(__file__).with_name("media_bridge.js").read_text(encoding="utf-8")

StatusCallback = Callable[[str, str], Awaitable[None]]


class JoinError(Exception):
    pass


def detect_platform(url: str) -> str:
    host = urlparse(url).netloc.lower()
    if host.endswith("meet.google.com"):
        return "meet"
    if "zoom.us" in host or "zoom.com" in host:
        return "zoom"
    return "generic"


def zoom_web_client_url(url: str, passcode: str | None = None) -> str:
    """https://x.zoom.us/j/123?pwd=abc -> https://app.zoom.us/wc/join/123?pwd=abc (browser client)."""
    parsed = urlparse(url)
    match = re.search(r"/(?:j|wc/join|wc|s)/(\d{9,12})", parsed.path)
    if not match:
        return url
    pwd = parse_qs(parsed.query).get("pwd", [None])[0]
    query = f"?pwd={pwd}" if pwd else ""
    return f"https://app.zoom.us/wc/join/{match.group(1)}{query}"


async def _click_first(page, selectors: list[str], timeout: float = 2000) -> bool:
    for selector in selectors:
        try:
            loc = page.locator(selector).first
            await loc.wait_for(state="visible", timeout=timeout)
            await loc.click()
            return True
        except Exception:
            continue
    return False


async def _fill_first(page, selectors: list[str], value: str, timeout: float = 2000) -> bool:
    for selector in selectors:
        try:
            loc = page.locator(selector).first
            await loc.wait_for(state="visible", timeout=timeout)
            await loc.fill(value)
            return True
        except Exception:
            continue
    return False


async def _visible(page, selectors: list[str]) -> bool:
    for selector in selectors:
        try:
            if await page.locator(selector).first.is_visible():
                return True
        except Exception:
            continue
    return False


MEET_NAME = ['input[aria-label="Your name"]', 'input[aria-label="이름"]', 'input[type="text"][jsname]']
MEET_JOIN = [
    'button:has-text("Join now")', 'button:has-text("Ask to join")',
    'button:has-text("지금 참여하기")', 'button:has-text("참여 요청")',
    'button:has-text("Gabung sekarang")', 'button:has-text("Minta bergabung")',
]
MEET_IN_CALL = ['button[aria-label*="Leave call"]', 'button[aria-label*="통화에서 나가기"]', 'button[aria-label*="Keluar dari panggilan"]']
MEET_DISMISS = ['button:has-text("Got it")', 'button:has-text("확인")', 'button:has-text("Dismiss")']

ZOOM_NAME = ["#input-for-name", 'input[aria-label*="name" i]', 'input[placeholder*="name" i]']
ZOOM_PASSCODE = ["#input-for-pwd", 'input[type="password"]']
ZOOM_JOIN = ['button.preview-join-button', 'button:has-text("Join")', 'button:has-text("참가")', 'button:has-text("Bergabung")']
ZOOM_IN_CALL = ['button[aria-label*="Leave" i]', 'button:has-text("Leave")', 'button:has-text("나가기")']
# The bot's Chrome runs with an English UI (see launch), but keep localized labels as a fallback.
ZOOM_AUDIO = [
    'button:has-text("Join Audio by Computer")', 'button:has-text("Join with Computer Audio")',
    'button:has-text("Join audio")', 'button[aria-label*="join audio" i]',
    'button:has-text("컴퓨터 오디오로 참가")', 'button:has-text("컴퓨터 오디오")', 'button:has-text("오디오 참가")',
    'button:has-text("Gabung dengan Audio Komputer")', 'button:has-text("Gabung Audio")',
]
ZOOM_VIDEO_ON = [
    'button[aria-label*="start my video" i]', 'button[aria-label*="start video" i]', 'button:has-text("Start Video")',
    'button:has-text("비디오 시작")', 'button:has-text("Mulai Video")',
]


class MeetingBot:
    def __init__(
        self,
        meeting_id: str,
        url: str,
        display_name: str,
        on_status: StatusCallback,
        passcode: str | None = None,
        profile_dir: Path | None = None,
    ) -> None:
        self.meeting_id = meeting_id
        self.url = url
        self.display_name = display_name
        self.passcode = passcode
        self.on_status = on_status
        self.platform = detect_platform(url)
        self.profile_dir = profile_dir or config.CHROME_PROFILE_DIR
        self._playwright = None
        self.context = None
        self.page = None
        # Set by the meeting: receives (frame, kind, payload) from the page's media bridge.
        self.on_bridge = None

    async def _from_page(self, source, kind: str, payload: str) -> None:
        if self.on_bridge is not None:
            await self.on_bridge(source["frame"], kind, payload)

    def bridge_url(self) -> str:
        return f"{config.BRIDGE_BASE_URL.rstrip('/')}/bridge/{self.meeting_id}"

    async def launch(self):
        from playwright.async_api import async_playwright

        self.profile_dir.mkdir(parents=True, exist_ok=True)
        self._playwright = await async_playwright().start()
        self.context = await self._playwright.chromium.launch_persistent_context(
            str(self.profile_dir),
            headless=config.HEADLESS,
            executable_path=config.CHROME_EXECUTABLE,
            channel=config.CHROME_CHANNEL,
            viewport={"width": 1280, "height": 800},
            permissions=["microphone", "camera"],
            locale="en-US",  # English meeting UI, so the join/audio button labels are predictable
            ignore_default_args=["--enable-automation", "--mute-audio"],
            args=[
                "--use-fake-ui-for-media-stream",  # auto-accept camera/mic prompts
                "--autoplay-policy=no-user-gesture-required",
                "--disable-blink-features=AutomationControlled",
                "--lang=en-US",
            ],
        )
        # Page -> bot channel that needs no network (see media_bridge.js).
        await self.context.expose_binding("__interpBridgeSend", self._from_page)
        config_js = f"window.__INTERP_BRIDGE_CONFIG__ = {json.dumps({'url': self.bridge_url()})};"
        await self.context.add_init_script(config_js + "\n" + BRIDGE_JS)
        self.page = self.context.pages[0] if self.context.pages else await self.context.new_page()
        return self.page

    async def join(self) -> None:
        await self.on_status("launching", f"Starting Chrome ({self.platform})")
        page = await self.launch()
        if self.platform == "meet":
            await self._join_meet(page)
        elif self.platform == "zoom":
            await self._join_zoom(page)
        else:
            await page.goto(self.url, wait_until="domcontentloaded")
            await self.on_status("joined", "Opened meeting page (generic platform)")

    async def _wait_admitted(self, page, in_call: list[str]) -> None:
        deadline = asyncio.get_running_loop().time() + config.ADMIT_TIMEOUT_SECONDS
        while asyncio.get_running_loop().time() < deadline:
            if await _visible(page, in_call):
                return
            await asyncio.sleep(1.0)
        raise JoinError("Timed out waiting to be admitted to the meeting")

    async def _join_meet(self, page) -> None:
        await page.goto(self.url, wait_until="domcontentloaded")
        await self.on_status("lobby", "Google Meet lobby")
        await _fill_first(page, MEET_NAME, self.display_name, timeout=8000)
        if not await _click_first(page, MEET_JOIN, timeout=15000):
            raise JoinError("Could not find the Meet join button (sign-in may be required for this meeting)")
        await self.on_status("waiting", "Waiting for the host to admit the interpreter")
        await self._wait_admitted(page, MEET_IN_CALL)
        await _click_first(page, MEET_DISMISS, timeout=1500)
        await self.on_status("joined", "Joined Google Meet")

    async def _join_zoom(self, page) -> None:
        await page.goto(zoom_web_client_url(self.url, self.passcode), wait_until="domcontentloaded")
        await self.on_status("lobby", "Zoom web client")
        if not await _fill_first(page, ZOOM_NAME, self.display_name, timeout=20000):
            raise JoinError("Could not find the Zoom name field")
        if self.passcode:
            await _fill_first(page, ZOOM_PASSCODE, self.passcode, timeout=1500)
        if not await _click_first(page, ZOOM_JOIN, timeout=10000):
            raise JoinError("Could not find the Zoom join button")
        await self.on_status("waiting", "Waiting for the host to admit the interpreter")
        await self._wait_admitted(page, ZOOM_IN_CALL)
        # "Join Audio" can be a two-step menu (button, then "by Computer"): try a few rounds.
        for _ in range(3):
            if not await _click_first(page, ZOOM_AUDIO, timeout=1500):
                break
            await asyncio.sleep(1.0)
        await _click_first(page, ZOOM_VIDEO_ON, timeout=3000)
        await self.on_status("joined", "Joined Zoom")

    async def ensure_audio(self) -> None:
        """Zoom sometimes shows "Join Audio" late or drops computer audio: join it again."""
        if self.page is None or self.platform != "zoom":
            return
        if await _visible(self.page, ZOOM_AUDIO):
            if await _click_first(self.page, ZOOM_AUDIO, timeout=1000):
                await self.on_status("audio", "Joined computer audio")

    async def leave(self) -> None:
        page = self.page
        try:
            if page is not None:
                if self.platform == "meet":
                    await _click_first(page, MEET_IN_CALL, timeout=2000)
                elif self.platform == "zoom":
                    if await _click_first(page, ZOOM_IN_CALL, timeout=2000):
                        await _click_first(page, ['button:has-text("Leave Meeting")', 'button:has-text("회의 나가기")'], timeout=2000)
                await asyncio.sleep(1.0)
        finally:
            if self.context is not None:
                await self.context.close()
            if self._playwright is not None:
                await self._playwright.stop()
            self.context = self.page = self._playwright = None
