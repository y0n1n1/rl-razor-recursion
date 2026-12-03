"""Render film.html frame by frame with headless Chrome, in parallel, and encode it with the mixed audio."""
import asyncio
import json
import os
import shutil
import subprocess
import sys

from playwright.async_api import async_playwright

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, "build")
FRAMES = os.path.join(BUILD, "frames")
CHROME = shutil.which("google-chrome")
WORKERS = 8


async def shoot(browser, frames, fps):
    page = await browser.new_page(viewport={"width": 1920, "height": 1080})
    await page.goto("file://" + os.path.join(HERE, "film.html"))
    await page.wait_for_function("window.__ready === true")
    for f in frames:
        await page.evaluate("t => seek(t)", f / fps)
        await page.screenshot(path=os.path.join(FRAMES, f"{f:06d}.jpg"), type="jpeg", quality=95)
    await page.close()


async def render(frames, fps):
    os.makedirs(FRAMES, exist_ok=True)
    async with async_playwright() as p:
        browser = await p.chromium.launch(executable_path=CHROME)
        await asyncio.gather(*(shoot(browser, frames[w::WORKERS], fps) for w in range(WORKERS)))
        await browser.close()


def main():
    timing = json.load(open(os.path.join(BUILD, "timing.json")))
    fps, total = timing["fps"], round(timing["duration"] * timing["fps"])
    if len(sys.argv) > 1:   # stills at the given seconds, for review
        asyncio.run(render([round(float(s) * fps) for s in sys.argv[1:]], fps))
        return
    shutil.rmtree(FRAMES, ignore_errors=True)
    asyncio.run(render(list(range(total)), fps))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", os.path.join(FRAMES, "%06d.jpg"),
                    "-i", os.path.join(BUILD, "mix.wav"), "-c:v", "libx264", "-profile:v", "high", "-pix_fmt", "yuv420p",
                    "-crf", "17", "-preset", "medium", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest",
                    os.path.join(BUILD, "film.mp4")], check=True)


if __name__ == "__main__":
    main()
