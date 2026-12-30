/**
 * Phase 15 Automated Screenshot & Animation Frame Capture (Playwright).
 *
 * Saves crisp PNGs into docs/screenshots/ for EVERY screen in both light and dark mode
 * (1440x900 desktop + 390x844 mobile), plus interactive states (Arena re-sort + comparison,
 * Query Inspector Stage-the-Focus + expanded chunk card, Router live prediction, Notebook
 * with bookmarked CC-BY-SA HotpotQA items) and frame sequences for dark-mode-wipe.gif
 * and arena-resort.gif.
 *
 * STRICT LICENCE COMPLIANCE:
 *   All Query Inspector, Chunking Lab, Faithfulness Lab, and Notebook captures use ONLY
 *   permissively licensed datasets (HotpotQA CC BY-SA 4.0 and Qasper CC BY 4.0).
 */
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';

const require = createRequire(new URL('../web/package.json', import.meta.url));
const { chromium } = require('playwright');

const BASE_URL = process.env.RAGARENA_URL || 'http://127.0.0.1:4173';
const OUT_DIR = path.resolve('docs/screenshots');
const WIPE_FRAMES = path.join(OUT_DIR, '_frames_wipe');
const RESORT_FRAMES = path.join(OUT_DIR, '_frames_resort');

fs.mkdirSync(OUT_DIR, { recursive: true });
fs.mkdirSync(WIPE_FRAMES, { recursive: true });
fs.mkdirSync(RESORT_FRAMES, { recursive: true });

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

async function setTheme(page, theme) {
  await page.evaluate((t) => {
    localStorage.setItem('ragarena-theme', t);
    document.documentElement.dataset.theme = t;
    document.documentElement.classList.toggle('dark', t === 'dark');
    document.documentElement.style.colorScheme = t;
  }, theme);
  await page.waitForTimeout(180);
}

async function main() {
  const browser = await launchBrowser();
  const context = await browser.newContext({
    viewport: { width: 1440, height: 900 },
    deviceScaleFactor: 1,
  });
  const page = await context.newPage();

  // Seed 2 real HotpotQA CC-BY-SA-4.0 bookmarks for Notebook screenshots
  await page.goto(`${BASE_URL}/inspector`, { waitUntil: 'networkidle' });
  await page.waitForTimeout(700);
  await page.getByRole('button', { name: 'Bookmark query' }).nth(0).click();
  await page.waitForTimeout(180);
  await page.getByRole('button', { name: 'Bookmark query' }).nth(1).click();
  await page.waitForTimeout(180);

  const screens = [
    { key: 'overview', path: '/' },
    { key: 'arena', path: '/arena' },
    { key: 'inspector', path: '/inspector' },
    { key: 'chunking', path: '/chunking' },
    { key: 'tradeoffs', path: '/tradeoffs' },
    { key: 'router', path: '/router' },
    { key: 'failures', path: '/failures' },
    { key: 'faithfulness', path: '/faithfulness' },
    { key: 'notebook', path: '/notebook' },
    { key: 'about', path: '/about' },
  ];

  for (const sc of screens) {
    await page.goto(`${BASE_URL}${sc.path}`, { waitUntil: 'networkidle' });
    await page.waitForTimeout(950); // allow DecodeText to resolve completely

    // Trigger live router prediction so Router Lab shows rich result card
    if (sc.key === 'router') {
      await page.getByTestId('router-predict-btn').click();
      await page.waitForTimeout(600);
    }

    await setTheme(page, 'light');
    await page.screenshot({ path: path.join(OUT_DIR, `${sc.key}-light.png`) });
    console.log(`[PNG] ${sc.key}-light.png`);

    await setTheme(page, 'dark');
    await page.screenshot({ path: path.join(OUT_DIR, `${sc.key}-dark.png`) });
    console.log(`[PNG] ${sc.key}-dark.png`);
  }

  // Interactive state 1: Arena re-sorted by Latency p95 + head-to-head comparison expanded
  await page.goto(`${BASE_URL}/arena`, { waitUntil: 'networkidle' });
  await setTheme(page, 'dark');
  await page.waitForTimeout(950);
  await page.screenshot({ path: path.join(RESORT_FRAMES, 'frame_00.png') });
  await page.getByRole('tab', { name: 'Latency p95' }).click();
  for (let i = 1; i <= 5; i++) {
    await page.waitForTimeout(90);
    await page.screenshot({ path: path.join(RESORT_FRAMES, `frame_0${i}.png`) });
  }
  await page.getByRole('tab', { name: 'Recall@10' }).click();
  for (let i = 6; i <= 9; i++) {
    await page.waitForTimeout(100);
    await page.screenshot({ path: path.join(RESORT_FRAMES, `frame_0${i}.png`) });
  }
  await page.getByRole('tab', { name: 'nDCG@10' }).click();
  await page.waitForTimeout(450);
  const compareBtns = page.getByRole('button', { name: /Compare/i });
  await compareBtns.nth(0).click();
  await compareBtns.nth(3).click();
  await page.waitForTimeout(350);
  await page.screenshot({ path: path.join(OUT_DIR, 'arena-compare-dark.png') });
  console.log('[PNG] arena-compare-dark.png');

  // Interactive state 2: Query Inspector Stage-the-Focus + Expanded Chunk Card (HotpotQA CC-BY-SA)
  await page.goto(`${BASE_URL}/inspector`, { waitUntil: 'networkidle' });
  await setTheme(page, 'dark');
  await page.waitForTimeout(850);
  // Expand the first chunk card in place
  const chunkCard = page.locator('div[role="button"]').first();
  if (await chunkCard.count()) {
    await chunkCard.click();
    await page.waitForTimeout(250);
  }
  await page.getByTestId('stage-focus-btn').click();
  await page.waitForTimeout(400);
  await page.screenshot({ path: path.join(OUT_DIR, 'inspector-stage-focus-dark.png') });
  console.log('[PNG] inspector-stage-focus-dark.png');

  // Interactive state 3: Dark Mode Wipe frame sequence (light -> dark circular clip-path)
  await page.goto(`${BASE_URL}/`, { waitUntil: 'networkidle' });
  await setTheme(page, 'light');
  await page.waitForTimeout(950);
  await page.screenshot({ path: path.join(WIPE_FRAMES, 'frame_00.png') });
  await page.getByTestId('theme-toggle').click();
  for (let i = 1; i <= 10; i++) {
    await page.waitForTimeout(65);
    const framePath = path.join(WIPE_FRAMES, `frame_${String(i).padStart(2, '0')}.png`);
    await page.screenshot({ path: framePath });
    if (i === 4) {
      fs.copyFileSync(framePath, path.join(OUT_DIR, 'dark-mode-wipe-mid.png'));
    }
  }
  console.log('[PNG] dark-mode-wipe-mid.png + wipe frames');

  // Mobile screenshots (390x844)
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto(`${BASE_URL}/`, { waitUntil: 'networkidle' });
  await setTheme(page, 'dark');
  await page.waitForTimeout(950);
  await page.screenshot({ path: path.join(OUT_DIR, 'mobile-overview-dark.png') });
  console.log('[PNG] mobile-overview-dark.png');

  await page.goto(`${BASE_URL}/arena`, { waitUntil: 'networkidle' });
  await setTheme(page, 'light');
  await page.waitForTimeout(950);
  await page.screenshot({ path: path.join(OUT_DIR, 'mobile-arena-light.png') });
  console.log('[PNG] mobile-arena-light.png');

  await browser.close();
  console.log('=== ALL PHASE 15 SCREENSHOTS CAPTURED ===');
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
