from pathlib import Path
import json,tempfile
from playwright.sync_api import sync_playwright
o=Path(__file__).resolve().parent
p=Path(tempfile.mkdtemp())
s='<style>body{margin:0}div{display:inline-block;width:149px;height:108px;vertical-align:top}img{display:block;max-width:148px;max-height:85px}</style>'
for n in json.loads((o/'picnames.json').read_text()):
 s+=f'<div>{n.split("-")[0][9:]}<img src="{(Path("data/metadata/images")/n).resolve().as_uri()}"></div>'
(p/'i.html').write_text(s)
with sync_playwright() as w:
 b=w.chromium.launch(executable_path=r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe',headless=True)
 page=b.new_page(viewport={'width':1200,'height':1300})
 page.goto((p/'i.html').as_uri())
 assert page.evaluate("Array.from(document.images).every(i=>i.naturalWidth>0)")
 page.screenshot(path=p/'i.png',full_page=True)
 print(p/'i.png')
