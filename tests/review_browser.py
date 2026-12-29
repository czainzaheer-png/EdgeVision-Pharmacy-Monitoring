"""Optional real browser check against the installed app; requires installed Playwright + Chrome/Edge."""
from playwright.sync_api import sync_playwright
from pathlib import Path
import sys

url=sys.argv[1] if len(sys.argv)>1 else 'http://127.0.0.1:8502'
clip=Path(sys.argv[2]) if len(sys.argv)>2 else next(iter(sorted(Path('Demo Videos').glob('*.mp4'))),None)
if not clip:
    raise SystemExit('Provide a browser-compatible MP4 recording as the second argument')
with sync_playwright() as p:
    try:
        browser=p.chromium.launch(channel='msedge',headless=True)
    except Exception:
        browser=p.chromium.launch(channel='chrome',headless=True)
    page=browser.new_page(viewport={'width':1480,'height':1050})
    page.goto(url)
    page.get_by_text('Video Analysis',exact=True).first.click()
    page.locator('input[type=file]').set_input_files(str(clip.resolve()))
    video=page.locator('video')
    video.wait_for(timeout=60000)
    assert video.count()==1
    video.evaluate('v=>v.play()')
    page.wait_for_timeout(1200)
    t=video.evaluate('v=>{v.pause();return v.currentTime}')
    page.wait_for_timeout(600)
    assert t>0 and abs(video.evaluate('v=>v.currentTime')-t)<.001
    target=min(3.25,video.evaluate('v=>v.duration')/2)
    video.evaluate('(v,t)=>v.currentTime=t',target)
    page.wait_for_timeout(500)
    assert abs(video.evaluate('v=>v.currentTime')-target)<.1
    print('Seek test:',page.locator('#clock').inner_text(),page.locator('#activity').inner_text())
    video.evaluate('v=>v.play()')
    page.wait_for_timeout(600)
    assert video.evaluate('v=>v.currentTime')>target
    print('PASS: single player, play, pause, seek, resume')
    print('Model status:',page.locator('#state').inner_text())
    browser.close()
