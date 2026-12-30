/**
 * Phase R7 Automated Screenshot & Animation Frame Capture (Playwright) for RAG Arena UI v2.
 *
 * Captures:
 *  - Every screen (10 screens) in Paper (dimmer=0) and Slate (dimmer=1) at 1440x900 (20 PNGs).
 *  - Mobile (390x844) views: mobile-overview-slate.png and mobile-arena-paper.png (2 PNGs).
 *  - 10 feature-state screenshots:
 *      state-scrollytelling-step.png, state-chunking-scrub.png, state-command-palette.png,
 *      state-rank-river-dropped.png, state-quality-landscape.png, state-constellation.png,
 *      state-loupe-compare.png, state-latency-flame.png, state-investigation-board.png,
 *      state-mid-dimmer.png.
 *  - Frame sequences for two concise GIFs (stitched by scripts/build_gifs.py):
 *      _frames_scrub  -> docs/screenshots/scrub-chunking.gif
 *      _frames_river  -> docs/screenshots/rank-river-replay.gif
 *
 * STRICT LICENCE COMPLIANCE:
 *  All Query Inspector, Chunking Lab, Faithfulness Lab, and Investigation Board captures use
 *  ONLY permissively licensed datasets (HotpotQA CC BY-SA 4.0 and Qasper CC BY 4.0).
 */
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';

const require = createRequire(new URL('../web/package.json', import.meta.url));
const { chromium } = require('playwright');

const BASE_URL = process.env.RAGARENA_URL || 'http://127.0.0.1:4173';
const API_URL = process.env.RAGARENA_API_URL || 'http://127.0.0.1:8000';
const OUT_DIR = path.resolve('docs/screenshots');
const SCRUB_FRAMES = path.join(OUT_DIR, '_frames_scrub');
const RIVER_FRAMES = path.join(OUT_DIR, '_frames_river');

fs.mkdirSync(OUT_DIR, { recursive: true });
fs.mkdirSync(SCRUB_FRAMES, { recursive: true });
fs.mkdirSync(RIVER_FRAMES, { recursive: true });

async function waitForUrl(url, timeoutMs = 20000) {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    try {
      const res = await fetch(url);
      if (res.ok) return;
    } catch {
      // retry
    }
    await new Promise((r) => setTimeout(r, 250));
  }
  throw new Error(`Timed out waiting for ${url}`);
}

async function launchBrowser() {
  for (const opts of [
    { channel: 'chrome', headless: true },
    { channel: 'msedge', headless: true },
    { headless: true },
  ]) {
    try {
      return await chromium.launch(opts);
    } catch {
      // try next
    }
  }
  throw new Error('No Chromium/Chrome/Edge binary available');
}

async function setDimmer(page, value) {
  const slider = page.getByTestId('theme-dimmer-slider');
  if (await slider.count()) {
    await slider.fill(String(value));
  } else {
    await page.evaluate((v) => {
      localStorage.setItem('ragarena-dimmer-v2', String(v));
      document.documentElement.dataset.dimmer = String(v);
    }, value);
  }
  await page.waitForTimeout(180);
}

async function waitForBodyText(page, expected, timeout = 10000) {
  await page.waitForFunction(
    (txt) => document.body && document.body.innerText.includes(txt),
    expected,
    { timeout },
  );
}

async function main() {
  await waitForUrl(`${API_URL}/health`);
  await waitForUrl(BASE_URL);

  const browser = await launchBrowser();
  try {
    const context = await browser.newContext({
      viewport: { width: 1440, height: 900 },
      deviceScaleFactor: 1,
    });
    const page = await context.newPage();

    // Seed Investigation Board with 2 HotpotQA (CC BY-SA 4.0) queries + 1 pipeline + 1 note + connector
    await page.goto(`${BASE_URL}/inspector`, { waitUntil: 'domcontentloaded' });
    await waitForBodyText(page, 'Rank River');
    await page.getByRole('button', { name: /Pin to Board/i }).first().click();
    await page.waitForTimeout(150);

    await page.goto(`${BASE_URL}/arena`, { waitUntil: 'domcontentloaded' });
    await waitForBodyText(page, 'Leaderboard');
    await page.getByRole('button', { name: /Pin .* to Investigation Board/i }).first().click();
    await page.waitForTimeout(150);

    await page.goto(`${BASE_URL}/notebook`, { waitUntil: 'domcontentloaded' });
    await waitForBodyText(page, 'Investigation Board');
    await page.getByTestId('board-add-note').click();
    await page.waitForTimeout(180);
    // Connect first two cards on the canvas so connector edge is visible in screenshots
    const connectBtns = page.getByRole('button', { name: /Connect/i });
    if ((await connectBtns.count()) >= 2) {
      await connectBtns.nth(0).click();
      await page.waitForTimeout(120);
      await connectBtns.nth(1).click();
      await page.waitForTimeout(180);
    }

    // 1. All 10 screens in Paper (dimmer=0) and Slate (dimmer=1) at 1440x900
    const screens = [
      { key: 'overview', path: '/', expect: 'Skip to data' },
      { key: 'arena', path: '/arena', expect: 'Leaderboard' },
      { key: 'inspector', path: '/inspector', expect: 'Rank River' },
      { key: 'chunking', path: '/chunking', expect: 'Chunking' },
      { key: 'tradeoffs', path: '/tradeoffs', expect: 'Quality Landscape' },
      { key: 'router', path: '/router', expect: 'Router Lab' },
      { key: 'failures', path: '/failures', expect: 'Failure Atlas' },
      { key: 'faithfulness', path: '/faithfulness', expect: 'Faithfulness Lab' },
      { key: 'board', path: '/notebook', expect: 'Investigation Board' },
      { key: 'about', path: '/about', expect: 'Methodology' },
    ];

    for (const sc of screens) {
      await page.goto(`${BASE_URL}${sc.path}`, { waitUntil: 'domcontentloaded' });
      await waitForBodyText(page, sc.expect);
      await page.waitForTimeout(350);

      if (sc.key === 'router') {
        await page.getByTestId('router-predict-btn').click();
        await waitForBodyText(page, 'Recommended');
        await page.waitForTimeout(250);
      }

      await setDimmer(page, 0);
      await page.screenshot({ path: path.join(OUT_DIR, `${sc.key}-paper.png`) });
      console.log(`[PNG] ${sc.key}-paper.png`);

      await setDimmer(page, 1);
      await page.screenshot({ path: path.join(OUT_DIR, `${sc.key}-slate.png`) });
      console.log(`[PNG] ${sc.key}-slate.png`);
    }

    // 2. Feature state: Scrollytelling step (Step 4 — Chunking / Fine-tuning on Overview)
    await page.goto(`${BASE_URL}/`, { waitUntil: 'domcontentloaded' });
    await waitForBodyText(page, 'Skip to data');
    await setDimmer(page, 0);
    const step3 = page.locator('[data-step-index="3"]');
    if (await step3.count()) {
      await step3.scrollIntoViewIfNeeded();
      await step3.click();
      await page.waitForTimeout(300);
    }
    await page.screenshot({ path: path.join(OUT_DIR, 'state-scrollytelling-step.png') });
    console.log('[PNG] state-scrollytelling-step.png');

    // 3. Feature state: Mid-Dimmer (0.52 Mid Slate) on Overview
    await page.evaluate(() => window.scrollTo(0, 0));
    await setDimmer(page, 0.52);
    await page.waitForTimeout(220);
    await page.screenshot({ path: path.join(OUT_DIR, 'state-mid-dimmer.png') });
    console.log('[PNG] state-mid-dimmer.png');

    // 4. Feature state: Command Palette open (Ctrl+K with structured query)
    await setDimmer(page, 1);
    await page.keyboard.press('Control+k');
    await page.waitForTimeout(200);
    await page.keyboard.type('compare bm25 hybrid on fiqa');
    await page.waitForTimeout(200);
    await page.screenshot({ path: path.join(OUT_DIR, 'state-command-palette.png') });
    console.log('[PNG] state-command-palette.png');
    await page.keyboard.press('Escape');
    await page.waitForTimeout(150);

    // 5. Feature state: Chunking Lab scrub + Qasper (CC BY 4.0) boundary spans + GIF frames
    await page.goto(`${BASE_URL}/chunking`, { waitUntil: 'domcontentloaded' });
    await waitForBodyText(page, 'Chunking');
    await setDimmer(page, 0);
    await page.waitForTimeout(300);
    const scrubCtrl = page.getByRole('spinbutton').first();
    await scrubCtrl.focus();
    await page.screenshot({ path: path.join(SCRUB_FRAMES, 'frame_00.png') });
    await page.keyboard.press('ArrowLeft');
    await page.waitForTimeout(250);
    await page.screenshot({ path: path.join(SCRUB_FRAMES, 'frame_01.png') });
    await page.screenshot({ path: path.join(OUT_DIR, 'state-chunking-scrub.png') });
    await page.keyboard.press('ArrowRight');
    await page.waitForTimeout(250);
    await page.screenshot({ path: path.join(SCRUB_FRAMES, 'frame_02.png') });
    await page.keyboard.press('ArrowRight');
    await page.waitForTimeout(250);
    await page.screenshot({ path: path.join(SCRUB_FRAMES, 'frame_03.png') });
    await page.keyboard.press('ArrowLeft');
    await page.waitForTimeout(250);
    await page.screenshot({ path: path.join(SCRUB_FRAMES, 'frame_04.png') });
    console.log('[PNG] state-chunking-scrub.png + 5 scrub frames');

    // 6. Feature state: Trade-Offs Quality Landscape (F4) with probe & Pareto ridge
    await page.goto(`${BASE_URL}/tradeoffs`, { waitUntil: 'domcontentloaded' });
    await waitForBodyText(page, 'Quality Landscape');
    await setDimmer(page, 0);
    await page.waitForTimeout(300);
    await page.screenshot({ path: path.join(OUT_DIR, 'state-quality-landscape.png') });
    console.log('[PNG] state-quality-landscape.png');

    // 7. Feature state: Arena Pipeline Constellation MDS (F9)
    await page.goto(`${BASE_URL}/arena`, { waitUntil: 'domcontentloaded' });
    await waitForBodyText(page, 'Leaderboard');
    await setDimmer(page, 1);
    await page.getByRole('tab', { name: /Constellation/i }).click();
    await waitForBodyText(page, 'MDS');
    await page.waitForTimeout(350);
    await page.screenshot({ path: path.join(OUT_DIR, 'state-constellation.png') });
    console.log('[PNG] state-constellation.png');

    // 8. Feature states on Query Inspector (HotpotQA CC BY-SA 4.0):
    //    - Rank River with dropped gold evidence ("Partial" / "Rank Miss" filter) + replay GIF frames
    //    - Loupe Compare (F11)
    //    - Latency Flame View (F12)
    await page.goto(`${BASE_URL}/inspector`, { waitUntil: 'domcontentloaded' });
    await waitForBodyText(page, 'Rank River');
    await setDimmer(page, 0);
    const partialBtn = page.getByRole('button', { name: /Partial/i }).first();
    if (await partialBtn.count()) {
      await partialBtn.click();
      await page.waitForTimeout(350);
    }
    await page.screenshot({ path: path.join(OUT_DIR, 'state-rank-river-dropped.png') });
    console.log('[PNG] state-rank-river-dropped.png');

    // Capture Rank River timeline scrubber frames (0% -> 100%)
    const riverSlider = page.getByRole('slider', { name: /Rank river stage timeline scrubber/i });
    if (await riverSlider.count()) {
      const stops = ['0', '0.2', '0.4', '0.6', '0.8', '1'];
      for (let i = 0; i < stops.length; i++) {
        await riverSlider.fill(stops[i]);
        await page.waitForTimeout(140);
        await page.screenshot({ path: path.join(RIVER_FRAMES, `frame_${String(i).padStart(2, '0')}.png`) });
      }
      console.log('[GIF FRAMES] 6 rank-river replay frames');
    }

    await page.getByRole('tab', { name: /Loupe Compare/i }).click();
    await page.waitForTimeout(300);
    await page.screenshot({ path: path.join(OUT_DIR, 'state-loupe-compare.png') });
    console.log('[PNG] state-loupe-compare.png');

    await page.getByRole('tab', { name: /Latency Flame/i }).click();
    await waitForBodyText(page, 'ms');
    await page.waitForTimeout(250);
    await page.screenshot({ path: path.join(OUT_DIR, 'state-latency-flame.png') });
    console.log('[PNG] state-latency-flame.png');

    // 9. Feature state: Investigation Board (F8) canvas in Paper with pinned HotpotQA card, pipeline, note & connector
    await page.goto(`${BASE_URL}/notebook`, { waitUntil: 'domcontentloaded' });
    await waitForBodyText(page, 'Investigation Board');
    await setDimmer(page, 0);
    await page.waitForTimeout(300);
    await page.screenshot({ path: path.join(OUT_DIR, 'state-investigation-board.png') });
    console.log('[PNG] state-investigation-board.png');

    // 10. Mobile screenshots (390x844)
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto(`${BASE_URL}/`, { waitUntil: 'domcontentloaded' });
    await waitForBodyText(page, 'Skip to data');
    await setDimmer(page, 1);
    await page.waitForTimeout(300);
    await page.screenshot({ path: path.join(OUT_DIR, 'mobile-overview-slate.png') });
    console.log('[PNG] mobile-overview-slate.png');

    await page.goto(`${BASE_URL}/arena`, { waitUntil: 'domcontentloaded' });
    await waitForBodyText(page, 'Leaderboard');
    await setDimmer(page, 0);
    await page.waitForTimeout(300);
    await page.screenshot({ path: path.join(OUT_DIR, 'mobile-arena-paper.png') });
    console.log('[PNG] mobile-arena-paper.png');
  } finally {
    await browser.close();
  }
  console.log('\nAll UI v2 screenshots and GIF frames captured in docs/screenshots/.');
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
