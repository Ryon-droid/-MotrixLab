"""Capture real source text and the live TensorBoard UI; no fabricated data."""
import html
from pathlib import Path
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[1]
PACKAGE=ROOT/'source/motrix_envs/src/motrix_envs/locomotion/go1_waypoint'


def source_panel(page,name,path,start,end,highlights):
    lines=path.read_text().splitlines()
    rows=''.join(f'<div class="line {"hl" if any(x in lines[n-1] for x in highlights) else ""}"><span>{n:3}</span> {html.escape(lines[n-1])}</div>' for n in range(start,min(end,len(lines))+1))
    text=f'''<!doctype html><meta charset="utf-8"><style>
    body{{margin:0;background:#172333;color:#e1e8f1;font:15px/1.65 "DejaVu Sans Mono",monospace;}}
    header{{padding:18px;background:#24364d;font-size:16px;}}main{{padding:15px 5px;}}
    .line{{white-space:pre;padding:0 14px;}}.line span{{color:#8fa4bc;}}.hl{{background:#65501b;color:#fff3bf;}}
    footer{{padding:15px;font-size:13px;color:#b4c6dc;}}</style>
    <header>Week 7 · Authorized reconstruction (not original course package)<br>{html.escape(str(path.relative_to(ROOT)))}</header>
    <main>{rows}</main><footer>Actual file content rendered in browser; A/B snapshots were saved before each process.</footer>'''
    out=ROOT/'evidence'/f'{name}.html';out.write_text(text)
    page.set_viewport_size({'width':1500,'height':300})
    page.goto(out.as_uri());page.screenshot(path=str(out.with_suffix('.png')),full_page=True)


def main():
    with sync_playwright() as p:
        b=p.chromium.launch(executable_path='/usr/bin/google-chrome',args=['--no-sandbox'])
        page=b.new_page()
        source_panel(page,'code_cfg',PACKAGE/'cfg.py',13,38,['slow_radius'])
        source_panel(page,'code_env',PACKAGE/'env.py',25,39,['task =','slow_radius='])
        source_panel(page,'code_logic',PACKAGE/'logic.py',5,24,['slow_radius','approach_factor','vx =','stop_radius'])
        for g in 'AB': source_panel(page,f'cfg_{g}',ROOT/f'evidence/replay_{g}/cfg.py',13,26,['slow_radius'])
        page.set_viewport_size({'width':1450,'height':900})
        page.goto('http://127.0.0.1:6009/#scalars',wait_until='networkidle')
        page.wait_for_timeout(2500)
        print(page.locator('input').evaluate_all('(es)=>es.map(e=>({type:e.type,placeholder:e.placeholder,aria:e.getAttribute("aria-label")}))'))
        # TensorBoard's tag filter is the text field with a tag-filter placeholder.
        fields=page.locator('input')
        for i in range(fields.count()):
            e=fields.nth(i)
            if 'tag' in (e.get_attribute('placeholder') or '').lower():
                e.fill('^Loss/value$');break
        else:fields.nth(3).fill('^Loss/value$')
        page.wait_for_timeout(1500)
        page.get_by_text('Ignore outliers in chart scaling',exact=True).click()
        numbers=page.locator('input[type="number"]')
        if numbers.count():numbers.first.fill('0');numbers.first.press('Enter')
        page.wait_for_timeout(1000)
        page.mouse.click(397,446)
        page.wait_for_timeout(1200)
        page.locator('[title="Fit domain to data"]').first.click()
        page.wait_for_timeout(600)
        page.screenshot(path=str(ROOT/'evidence/tensorboard_value.png'),clip={'x':0,'y':0,'width':1450,'height':690})
        b.close()


if __name__=='__main__':main()
