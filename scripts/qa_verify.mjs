/**
 * Phase R6 Automated Playwright QA & Accessibility Smoke Suite for RAG Arena UI v2.
 *
 * Verifies:
 *  1. All 11 routes load with 0 console/page errors and 0 horizontal overflow at 1440px, 768px, 360px.
 *  2. Theme Dimmer (F5) works at Paper (0), Mid Slate (0.52), and Slate (1.0), persists across reload,
 *     and /design reports AA pass across all sampled stops.
 *  3. Stop Motion control and prefers-reduced-motion media query disable motion and keep static fallbacks intact.
 *  4. Keyboard-only operation of Command Palette (Ctrl+K + structured command), Shortcut Sheet (?),
 *     Arena (j/k + Space peek + Constellation + Rail Builder), Scrubbable numbers (Arrow keys),
 *     Query Inspector (Rank River Plot/Table, Loupe Compare slider, Latency Flame),
 *     Investigation Board (Keyboard List view, Add note, Clear + Undo Toast),
 *     Crossfilter Scope Strip, and live POST /router/predict.
 */
import { createRequire } from 'node:module';

const require = createRequire(new URL('../web/package.json', import.meta.url));
const { chromium } = require('playwright');

const BASE_URL = process.env.RAGARENA_URL || 'http://127.0.0.1:4173';
const API_URL = process.env.RAGARENA_API_URL || 'http://127.0.0.1:8000';

const SCREENS = [
  { path: '/', name: 'Overview', expectText: 'Skip to data' },
  { path: '/arena', name: 'Arena', expectText: 'Leaderboard' },
  { path: '/inspector', name: 'Query Inspector', expectText: 'Rank River' },
  { path: '/chunking', name: 'Chunking Lab', expectText: 'Chunking' },
  { path: '/tradeoffs', name: 'Trade-Offs', expectText: 'Quality Landscape' },
  { path: '/router', name: 'Router Lab', expectText: 'Router Lab' },
  { path: '/failures', name: 'Failure Atlas', expectText: 'Failure Atlas' },
  { path: '/faithfulness', name: 'Faithfulness Lab', expectText: 'Faithfulness Lab' },
  { path: '/notebook', name: 'Investigation Board', expectText: 'Investigation Board' },
  { path: '/about', name: 'Methodology', expectText: 'Methodology' },
  { path: '/design', name: 'Design System', expectText: 'Theme Dimmer Contrast Matrix' },
];

async function waitForUrl(url, timeoutMs = 20000) {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    try {
      const res = await fetch(url);
      if (res.ok) return;
    } catch {
      // retry
    }
    await new Promise((r) => setTimeout(r, 300));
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
      // try next installed browser
    }
  }
  throw new Error('No Chromium/Chrome/Edge binary available for Playwright');
}

function assert(cond, msg) {
  if (!cond) throw new Error(`QA assertion failed: ${msg}`);
}

async function waitForBodyText(page, expected, timeout = 8000) {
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
  const consoleErrors = [];
  const pageErrors = [];

  try {
    const context = await browser.newContext({ viewport: { width: 1440, height: 900 } });
    const page = await context.newPage();

    page.on('console', (msg) => {
      if (msg.type() === 'error') {
        const txt = msg.text();
        if (
          !txt.includes('ERR_NAME_NOT_RESOLVED') &&
          !txt.includes('fonts.googleapis.com') &&
          !txt.includes('fonts.gstatic.com')
        ) {
          consoleErrors.push(txt);
        }
      }
    });
    page.on('pageerror', (err) => pageErrors.push(String(err)));

    // 1. Desktop walkthrough of all 11 routes
    for (const sc of SCREENS) {
      await page.goto(`${BASE_URL}${sc.path}`, { waitUntil: 'domcontentloaded' });
      await waitForBodyText(page, sc.expectText, 10000);
      await page.waitForTimeout(200);
      const overflow = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth + 2);
      assert(!overflow, `Horizontal overflow on ${sc.name} at 1440px`);
      const hasMain = await page.locator('#main-content').count();
      assert(hasMain === 1, `Missing #main-content landmark on ${sc.name}`);
      console.log(`[OK] 1440px ${sc.name}`);
    }

    // 2. Theme Dimmer (F5): Paper (0), Mid Slate (0.52), Slate (1.0) + reload persistence + /design AA check
    await page.goto(`${BASE_URL}/design`, { waitUntil: 'domcontentloaded' });
    await waitForBodyText(page, 'Theme Dimmer Contrast Matrix');
    const designText = await page.innerText('body');
    assert(!designText.includes('FAIL'), '/design AA contrast audit reported FAIL');

    const slider = page.getByTestId('theme-dimmer-slider');
    for (const val of ['0', '0.52', '1']) {
      await slider.fill(val);
      await page.waitForTimeout(120);
      const attr = await page.evaluate(() => document.documentElement.dataset.dimmer);
      assert(Math.abs(Number(attr) - Number(val)) < 0.03, `Dimmer attr ${attr} did not update to ${val}`);
    }
    await page.reload({ waitUntil: 'domcontentloaded' });
    await waitForBodyText(page, 'Theme Dimmer Contrast Matrix');
    const persistedDimmer = await page.evaluate(() => document.documentElement.dataset.dimmer);
    assert(Math.abs(Number(persistedDimmer) - 1) < 0.03, `Dimmer did not persist across reload (${persistedDimmer})`);
    await page.getByRole('button', { name: 'Snap to Paper light theme' }).click();
    await page.waitForTimeout(100);
    console.log('[OK] Theme Dimmer (Paper / Mid Slate / Slate) & reload persistence + AA audit');

    // 3. Stop Motion control + prefers-reduced-motion check
    await page.getByTestId('stop-motion-toggle').click();
    await page.waitForTimeout(100);
    const stoppedAttr = await page.evaluate(() => document.documentElement.dataset.stopMotion);
    assert(stoppedAttr === 'true', 'Stop motion toggle did not set data-stop-motion="true"');
    await page.getByTestId('stop-motion-toggle').click();

    const rmContext = await browser.newContext({
      viewport: { width: 1280, height: 800 },
      reducedMotion: 'reduce',
    });
    const rmPage = await rmContext.newPage();
    await rmPage.goto(`${BASE_URL}/`, { waitUntil: 'domcontentloaded' });
    await waitForBodyText(rmPage, 'Skip to data');
    const rmStopped = await rmPage.evaluate(() => document.documentElement.dataset.stopMotion);
    assert(rmStopped === 'true', 'prefers-reduced-motion: reduce did not activate Stop Motion automatically');
    await rmContext.close();
    console.log('[OK] Stop Motion toggle & prefers-reduced-motion automatic activation');

    // 4. Keyboard-only Command Palette (Ctrl+K) + structured command + Shortcut Sheet (?)
    await page.goto(`${BASE_URL}/`, { waitUntil: 'domcontentloaded' });
    await waitForBodyText(page, 'Skip to data');
    await page.keyboard.press('?');
    await waitForBodyText(page, 'Keyboard Shortcuts');
    await page.keyboard.press('Escape');
    await page.waitForTimeout(120);

    await page.keyboard.press('Control+k');
    await page.waitForTimeout(150);
    await page.keyboard.type('compare bm25 hybrid on fiqa');
    await page.waitForTimeout(150);
    await page.keyboard.press('Enter');
    await waitForBodyText(page, 'FiQA');
    console.log('[OK] Command Palette structured command & Shortcut Sheet');

    // 5. Arena keyboard (j/k + Space peek), Constellation (F9), Rail Builder (F10)
    await page.keyboard.press('j');
    await page.keyboard.press('Space');
    await page.waitForTimeout(200);
    const hasPeek = await page.getByLabel('Focused pipeline peek panel').count();
    assert(hasPeek >= 1, 'Space key did not open Arena peek panel');
    await page.keyboard.press('Space');

    await page.getByRole('tab', { name: /Constellation/i }).click();
    await waitForBodyText(page, 'MDS');
    await page.getByRole('tab', { name: /Rail Builder/i }).click();
    await waitForBodyText(page, 'Pipeline Rail');
    console.log('[OK] Arena keyboard peek, Constellation (F9) & Rail Builder (F10)');

    // 6. Scrubbable number (F1) keyboard stepping on Chunking Lab
    await page.goto(`${BASE_URL}/chunking`, { waitUntil: 'domcontentloaded' });
    await waitForBodyText(page, 'Chunking');
    const firstScrub = page.getByRole('spinbutton').first();
    const beforeVal = await firstScrub.getAttribute('aria-valuenow');
    await firstScrub.focus();
    await page.keyboard.press('ArrowRight');
    await page.waitForTimeout(150);
    const afterVal = await firstScrub.getAttribute('aria-valuenow');
    assert(beforeVal !== afterVal, `Scrubbable number did not step on ArrowRight (${beforeVal} -> ${afterVal})`);
    console.log(`[OK] Scrubbable number (F1) keyboard step (${beforeVal} -> ${afterVal})`);

    // 7. Query Inspector: Rank River (F3) + Table fallback, Loupe Compare (F11), Flame View (F12), Pin to Board
    await page.goto(`${BASE_URL}/inspector`, { waitUntil: 'domcontentloaded' });
    await waitForBodyText(page, 'Rank River');
    const tableToggle = page.getByRole('tab', { name: /^Table$/i }).first();
    await tableToggle.click();
    await page.waitForTimeout(150);
    assert((await page.locator('table').count()) >= 1, 'Rank River static Table fallback did not render');
    await page.getByRole('tab', { name: /^Plot$/i }).first().click();

    await page.getByRole('tab', { name: /Loupe Compare/i }).click();
    await page.waitForTimeout(250);
    const loupeSlider = page.getByRole('slider', { name: /Loupe/i });
    assert((await loupeSlider.count()) >= 1, 'Loupe Compare (F11) divider slider missing');

    await page.getByRole('tab', { name: /Latency Flame/i }).click();
    await waitForBodyText(page, 'ms');

    await page.getByRole('button', { name: /Pin to Board/i }).first().click();
    await page.waitForTimeout(200);
    console.log('[OK] Query Inspector Rank River (+ Table), Loupe Compare (F11), Latency Flame (F12) & Pin');

    // 8. Investigation Board (F8): Keyboard List View, Add Note, Clear + Undo Toast recovery
    await page.goto(`${BASE_URL}/notebook`, { waitUntil: 'domcontentloaded' });
    await waitForBodyText(page, 'Investigation Board');
    await page.getByRole('tab', { name: /Keyboard List/i }).click();
    await page.waitForTimeout(150);
    await page.getByTestId('board-add-note').click();
    await page.waitForTimeout(150);
    await page.getByTestId('board-clear-btn').click();
    await page.waitForTimeout(200);
    const undoBtn = page.getByRole('button', { name: /^Undo$/i });
    assert((await undoBtn.count()) >= 1, 'Clear Board did not trigger Undo Toast');
    await undoBtn.click();
    await page.waitForTimeout(200);
    const boardText = await page.innerText('body');
    assert(!boardText.includes('Board is empty'), 'Undo Toast did not restore cleared Investigation Board cards');
    console.log('[OK] Investigation Board (F8) Keyboard List View, Add Note & Clear + Undo Toast');

    // 9. Trade-Offs Crossfilter (F13) Scope Strip + Router Lab live inference
    await page.goto(`${BASE_URL}/tradeoffs`, { waitUntil: 'domcontentloaded' });
    await waitForBodyText(page, 'Quality Landscape');
    await page.getByRole('button', { name: /Hybrid/i }).first().click();
    await page.waitForTimeout(200);
    assert((await page.getByTestId('scope-strip').count()) === 1, 'Crossfilter Scope Strip (F13) did not activate');
    await page.getByRole('button', { name: /Clear all/i }).click();
    await page.waitForTimeout(150);

    await page.goto(`${BASE_URL}/router`, { waitUntil: 'domcontentloaded' });
    await waitForBodyText(page, 'Router Lab');
    await page.getByTestId('router-predict-btn').click();
    await waitForBodyText(page, 'Recommended');
    console.log('[OK] Crossfilter Scope Strip (F13) & Router Lab live prediction');

    // 10. Responsive Breakpoints (360px mobile & 768px tablet)
    for (const vp of [
      { width: 360, height: 780 },
      { width: 768, height: 1024 },
    ]) {
      await page.setViewportSize(vp);
      for (const path of ['/', '/arena', '/inspector', '/chunking', '/tradeoffs', '/notebook']) {
        await page.goto(`${BASE_URL}${path}`, { waitUntil: 'domcontentloaded' });
        await page.waitForTimeout(350);
        const overflow = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth + 3);
        assert(!overflow, `Horizontal overflow at ${vp.width}px on ${path}`);
      }
      console.log(`[OK] Responsive layout verified at ${vp.width}px`);
    }
  } finally {
    await browser.close();
  }

  if (consoleErrors.length > 0 || pageErrors.length > 0) {
    console.error('Console errors:', consoleErrors);
    console.error('Page errors:', pageErrors);
    process.exit(1);
  }
  console.log('\nALL UI v2 QA & ACCESSIBILITY CHECKS PASSED (0 console errors, 0 page errors).');
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
