import cv2
from playwright.sync_api import sync_playwright
from pathlib import Path
frame=cv2.imread("assets/bus.jpg")
writer=cv2.VideoWriter("sample.avi",cv2.VideoWriter_fourcc(*"MJPG"),8,(480,640))
for i in range(10):
    writer.write(cv2.resize(frame,(480,640)))
writer.release()
with sync_playwright() as p:
    browser=p.chromium.launch(channel="chrome",headless=True)
    page=browser.new_page(viewport={"width":1400,"height":1100})
    page.set_default_timeout(60000)
    page.goto("http://127.0.0.1:8527")
    for label,target,name in [("Overview","Hourly traffic","dashboard"),("Analytics","Saving","graphs"),("Alerts","Mark reviewed","alerts"),("Video analysis","People detected","detection"),("Upload video","frames decoded","upload")]:
        page.get_by_text(label,exact=True).first.click()
        if name=="upload":
            page.locator('input[type=file]').set_input_files("sample.avi")
            page.get_by_text("Analyze video",exact=True).click()
        try:
            page.get_by_text(target).first.wait_for(timeout=150000)
            if name=="dashboard":
                page.get_by_text("09:00",exact=True).first.wait_for(timeout=150000)
            if name=="graphs":
                body=page.locator("body").inner_text()
                assert all(v in body for v in ("32.4 GB","750 MB","972 GB","22.5 GB")),body
        finally:
            page.wait_for_timeout(4200)
            print(ascii(page.locator("body").inner_text()[-600:]),flush=True)
            page.evaluate("document.querySelector('[data-testid=stMain]')?.scrollTo(0,0)")
            page.wait_for_timeout(400)
            page.screenshot(path="docs/screenshots/"+name+".png")
        assert not page.locator('[data-testid=stException]').count()
    browser.close()
