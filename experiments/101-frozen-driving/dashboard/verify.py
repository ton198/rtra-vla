"""Check the published decisionFit viewer in a browser with networking disabled.

This exercises the portable HTML, including every image and the CSV download.
"""

import argparse
import csv
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

CHECK_FRAMES = """async () => {
 let frames=0;
 for (const view of [0,2]){
  page=view;
  for(const s of (view===0?stages:[selected])){
   stage=s;
   for(const road of DATA.routes)for(let j=0;j<3;j++){
    scene=road;task=j;i=0;render();
    if(view===0 && Boolean(reasons(ep.record,ep.ticks,j).length)===ep.record.success)
     throw Error('Scoring mismatch '+s+' '+key());
    for(let a=0;a<ep.ticks.length;a++){
     i=a;paint();
     const camera=document.getElementById('camera'), t=ep.ticks[i];
     await camera.decode();
     if(camera.naturalWidth!==512 || camera.naturalHeight!==288 ||
        document.getElementById('signal').innerHTML.includes('NaN') ||
        document.querySelector('#answer p').textContent!==(view===2?t.models[s]:t).text)
      throw Error('Invalid observation '+s+' '+key()+' '+i);
     frames++;
    }
   }
  }
 }
 return frames;
}"""


def verify(page: Page, html: Path, output: Path) -> None:
    """Validate offline interactions, navigation, score totals and image decoding."""
    errors = []
    page.on("pageerror", errors.append)
    page.goto(html.resolve().as_uri())
    page.click("#about")
    page.click("#close")
    page.click("#prev")
    start = int(page.input_value("#scrub"))
    page.click("#next")
    assert int(page.input_value("#scrub")) == start + 1
    page.click("#play")
    page.wait_for_function("i > 13", timeout=3000)
    page.click("#play")
    page.click('[data-page="2"]')
    page.click("[data-jump]")
    assert page.evaluate("ep.ticks[i].expert[2] > .05")
    for width in [390, 1440]:
        page.set_viewport_size({"width": width, "height": 840})
        for view in range(4):
            page.click(f'[data-page="{view}"]')
            if view == 1:
                for stage in ["initial", "joint", "online-1", "online-2"]:
                    page.click(f'[data-stage="{stage}"]')
                    assert (
                        stage.lower() == "initial"
                        or stage.lower() in page.inner_text(".cards2").lower()
                    )
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    assert page.evaluate(CHECK_FRAMES) == 1449
    with page.expect_download() as download:
        page.click("#export")
    download.value.save_as(output)
    with output.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream))[1:]
    assert len(rows) == len({tuple(row[:3]) for row in rows}) == 48
    for stage, passed, collisions in [
        ("initial", 3, 7),
        ("joint", 5, 1),
        ("online-1", 8, 0),
        ("online-2", 5, 2),
    ]:
        runs = [row for row in rows if row[0] == stage]
        assert len(runs) == 12
        assert sum(int(row[3]) for row in runs) == passed
        assert sum(int(row[4]) for row in runs) == collisions
    assert not errors, str(errors)[:500]
    print("Validated 1449 frames, 48 episodes, 4 tabs and the CSV offline.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("html", type=Path)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--chromium")
    args = parser.parse_args()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=args.chromium)
        verify(browser.new_page(offline=True), args.html, args.csv)
        browser.close()
