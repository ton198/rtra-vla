"""Export an offline dashboard to a timed split-screen H.264 comparison using Chromium.

The input is the generated HTML. No simulation or model is run during rendering.
"""

import argparse
import base64
import subprocess
from pathlib import Path

from playwright.sync_api import Page, sync_playwright


def render(page: Page, output: Path) -> None:
    """Encode original observations at half speed and hold each outcome for 1.4 seconds."""
    page.add_script_tag(path=str(Path(__file__).with_name("movie.js")))
    cases = page.evaluate("""() => [2,1,0].flatMap(j=>DATA.routes.map(road=>{
        const k=road+'-'+cases[j];
        return [k,Math.max(...['initial',selected].map(s=>DATA.episodes[s][k].ticks.length))]
    }))""")
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-n",
        "-f",
        "image2pipe",
        "-framerate",
        "5",
        "-vcodec",
        "mjpeg",
        "-i",
        "-",
        "-vf",
        "fps=25,format=yuv420p",
        "-c:v",
        "libx264",
        "-crf",
        "16",
        "-threads",
        "4",
        "-preset",
        "fast",
        "-movflags",
        "+faststart",
        str(output),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
        assert process.stdin
        for index, (key, count) in enumerate(cases, 1):
            for j in range(count + 1):
                jpeg = page.evaluate("args=>movie(...args)", [key, j, index])
                process.stdin.write(base64.b64decode(jpeg) * (7 if j == count else 1))
            print(index, key, count, flush=True)
        process.stdin.write(base64.b64decode(page.evaluate("scorecard()")) * 24)
        process.stdin.close()
        if process.wait():
            raise RuntimeError("ffmpeg video export failed")


def main() -> None:
    """Open a local dashboard and use an available Chromium installation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("html", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--chromium")
    args = parser.parse_args()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=args.chromium)
        page = browser.new_page()
        page.goto(args.html.resolve().as_uri())
        render(page, args.output)
        browser.close()


if __name__ == "__main__":
    main()
