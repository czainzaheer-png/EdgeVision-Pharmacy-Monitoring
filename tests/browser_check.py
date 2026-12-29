"""Optional local UI verification. Run against an isolated test copy only."""
import sys,time
from pathlib import Path
from playwright.sync_api import sync_playwright

def check(url,out):
    out.mkdir(exist_ok=True,parents=True)
    with sync_playwright() as p:
        b=p.chromium.launch(channel='chrome',headless=True)
        tab=b.new_page(viewport={'width':1500,'height':1150})
        tab.set_default_timeout(90000)
        tab.goto(url)
        def show(name):
            tab.get_by_text(name,exact=True).first.click()
            tab.get_by_role('heading',name=name).first.wait_for()
        def save(name):
            tab.wait_for_timeout(1250)
            tab.set_viewport_size({'width':1500,'height':1900 if name in ('overview','video','traffic','settings','about') else 1400})
            tab.wait_for_timeout(600)
            if tab.locator('[data-testid=stException]').count():
                raise AssertionError(tab.locator('[data-testid=stException]').first.inner_text())
            tab.screenshot(path=str(out/(name+'.png')),full_page=True)
            print('OK',name,flush=True)
        tab.get_by_text('Total visitors').first.wait_for()
        show('Video Analysis')
        tab.get_by_text('Sample image',exact=True).first.click()
        tab.get_by_role('button',name='Start',exact=False).first.click()
        tab.get_by_text('Scene summary').first.wait_for()
        save('person')
        tab.get_by_text('Sample video',exact=True).first.click()
        tab.get_by_role('button',name='Start',exact=False).first.click()
        tab.get_by_text('10 decoded',exact=False).first.wait_for(timeout=300000)
        tab.get_by_text('Complete · Sample video',exact=False).first.wait_for(timeout=300000)
        save('video')
        for title,file in [('Dashboard','overview'),('Customer Analytics','traffic'),('AI Incident Detection','activity'),('Incident History','history'),
            ('Live Monitoring','live'),('Queue Monitoring','queue'),('Restricted Areas','zones'),('Pharmacy Floor Plan','plan'),('Model Performance','metrics'),
            ('Storage Calculator','storage'),('Settings','settings'),('About Project','about')]:
            show(title)
            save(file)
        b.close()
if __name__=='__main__':
    check(sys.argv[1],Path(sys.argv[2]))
