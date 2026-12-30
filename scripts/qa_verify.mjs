/**
 * Phase 14 Automated Playwright QA Walkthrough:
 * Verifies all 10 screens + /design against live FastAPI + Vite preview,
 * checks console/page errors, Dark Mode Wipe persistence, interactive flows,
 * and responsive breakpoints (360px, 768px, 1440px).
 */
import { createRequire } from 'node:module';

const require = createRequire(new URL('../web/package.json', import.meta.url));
const { chromium } = require('playwright');

const BASE_URL = process.env.RAGARENA_URL || 'http://127.0.0.1:4173';

const SCREENS = [
  { path: '/', name: 'Overview', expectText: 'RAG Arena' },
  { path: '/arena', name: 'Arena', expectText: 'The RAG Arena' },
  { path: '/inspector', name: 'Query Inspector', expectText: 'Query Inspector' },
  { path: '/chunking', name: 'Chunking Lab', expectText: 'Chunking Lab' },
  { path: '/tradeoffs', name: 'Trade-Offs', expectText: 'Trade-Offs' },
  { path: '/router', name: 'Router Lab', expectText: 'Learned Query Router Lab' },
  { path: '/failures', name: 'Failure Atlas', expectText: 'Failure Atlas' },
  { path: '/faithfulness', name: 'Faithfulness Lab', expectText: 'Faithfulness Lab' },
  { path: '/notebook', name: 'Notebook', expectText: 'Research Notebook' },
  { path: '/about', name: 'About', expectText: 'About RAG Arena' },
  { path: '/design', name: 'Design System', expectText: 'Strategy-Family OKLCH Palette' },
];

async function launchBrowser() {
  for (const opts of [
    { channel: 'chrome', headless: true },
    { channel: 'msedge', headless: true },
    { headless: true },
  ]) {
    try {
      return await chromium.launch(opts);
    } catch {
      // try next installed browser
    }
  }
  throw new Error('No Chromium/Chrome/Edge binary available for Playwright');
}

async function main() {
  const browser = await launchBrowser();
  const context = await browser.newContext({ viewport: { width: 1440, height: 900 } });
  const page = await context.newPage();

  const consoleErrors = [];
  const pageErrors = [];
  page.on('console', (msg) => {
    if (msg.type() === 'error') {
      const txt = msg.text();
      // Ignore offline Google Fonts DNS resolution in air-gapped sandbox
      if (!txt.includes('ERR_NAME_NOT_RESOLVED')) {
        consoleErrors.push(txt);
      }
    }
  });
  page.on('pageerror', (err) => pageErrors.push(String(err)));

  // 1. Walk through every screen on desktop (1440x900)
  for (const sc of SCREENS) {
    await page.goto(`${BASE_URL}${sc.path}`, { waitUntil: 'networkidle' });
    await page.waitForTimeout(450);
    const bodyText = await page.innerText('body');
    if (!bodyText.includes(sc.expectText)) {
      console.error('Console errors so far:', consoleErrors);
      console.error('Page errors so far:', pageErrors);
      console.error('Body snippet:', bodyText.slice(0, 400));
      throw new Error(`Screen ${sc.name} missing expected text "${sc.expectText}"`);
    }
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth + 2);
    if (overflow) {
      throw new Error(`Horizontal overflow detected on ${sc.name} at 1440px`);
    }
    console.log(`[OK] 1440px ${sc.name}`);
  }

  // 2. Test Dark Mode Wipe toggle + zero-flash reload persistence
  await page.goto(`${BASE_URL}/`, { waitUntil: 'networkidle' });
  const beforeTheme = await page.evaluate(() => document.documentElement.dataset.theme);
  await page.getByTestId('theme-toggle').click();
  await page.waitForTimeout(800);
  const afterTheme = await page.evaluate(() => document.documentElement.dataset.theme);
  if (beforeTheme === afterTheme) {
    throw new Error(`Theme toggle failed to switch from ${beforeTheme}`);
  }
  await page.reload({ waitUntil: 'networkidle' });
  const reloadedTheme = await page.evaluate(() => document.documentElement.dataset.theme);
  if (reloadedTheme !== afterTheme) {
    throw new Error(`Theme did not persist across reload (${reloadedTheme} !== ${afterTheme})`);
  }
  console.log(`[OK] Dark Mode Wipe (${beforeTheme} -> ${afterTheme}) persisted across reload`);

  // 3. Test Arena metric re-sort + comparison card + Replay tournament
  await page.goto(`${BASE_URL}/arena`, { waitUntil: 'networkidle' });
  await page.waitForTimeout(400);
  await page.getByRole('tab', { name: 'Latency p95' }).click();
  await page.waitForTimeout(350);
  const compareButtons = page.getByRole('button', { name: /Compare/i });
  await compareButtons.nth(0).click();
  await compareButtons.nth(1).click();
  await page.waitForTimeout(300);
  const hasCompare = await page.innerText('body');
  if (!hasCompare.includes('Head-to-Head Pipeline Comparison')) {
    throw new Error('Arena in-place head-to-head comparison card did not expand');
  }
  console.log('[OK] Arena metric re-sort & in-place comparison');

  // 4. Test Query Inspector Stage-the-Focus + Bookmark -> Notebook
  await page.goto(`${BASE_URL}/inspector`, { waitUntil: 'networkidle' });
  await page.waitForTimeout(500);
  await page.getByTestId('stage-focus-btn').click();
  await page.waitForTimeout(300);
  await page.keyboard.press('Escape');
  await page.waitForTimeout(200);
  await page.getByRole('button', { name: 'Bookmark query' }).first().click();
  await page.waitForTimeout(300);
  const storedNb = await page.evaluate(() => localStorage.getItem('ragarena-notebook-v1'));
  if (!storedNb || storedNb === '[]') {
    throw new Error(`localStorage notebook empty after click: ${storedNb}`);
  }
  await page.goto(`${BASE_URL}/notebook`, { waitUntil: 'networkidle' });
  await page.waitForTimeout(300);
  const nbText = await page.innerText('body');
  if (nbText.includes('Your notebook is empty')) {
    throw new Error('Bookmarked query did not persist into Notebook');
  }
  console.log('[OK] Query Inspector Stage-the-Focus & Bookmark -> Notebook persistence');

  // 5. Test Router Lab live POST /router/predict
  await page.goto(`${BASE_URL}/router`, { waitUntil: 'networkidle' });
  await page.waitForTimeout(400);
  await page.getByTestId('router-predict-btn').click();
  await page.waitForTimeout(600);
  const routerText = await page.innerText('body');
  if (!routerText.includes('Recommended Strategy')) {
    throw new Error('Router Lab live /router/predict failed to render recommendation');
  }
  console.log('[OK] Router Lab live prediction');

  // 6. Test Responsive Breakpoints (360px mobile & 768px tablet)
  for (const vp of [
    { width: 360, height: 780 },
    { width: 768, height: 1024 },
  ]) {
    await page.setViewportSize(vp);
    for (const path of ['/', '/arena', '/inspector', '/tradeoffs']) {
      await page.goto(`${BASE_URL}${path}`, { waitUntil: 'networkidle' });
      await page.waitForTimeout(300);
      const overflow = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth + 3);
      if (overflow) {
        throw new Error(`Horizontal overflow at ${vp.width}px on ${path}`);
      }
    }
    console.log(`[OK] Responsive check passed at ${vp.width}px`);
  }

  await browser.close();

  if (consoleErrors.length > 0 || pageErrors.length > 0) {
    console.error('Console errors:', consoleErrors);
    console.error('Page errors:', pageErrors);
    process.exit(1);
  }
  console.log('=== PHASE 14 PLAYWRIGHT QA PASSED: 0 CONSOLE ERRORS, ALL FLOWS VERIFIED ===');
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
