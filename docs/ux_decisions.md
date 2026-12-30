# RAG Arena — UX & UI Engineering Decisions

This document maps every required interaction craft technique, UX law, and accessibility safeguard in `/web` to its exact implementation site and design rationale.

## 1. Visual Language & Design System

| Technique | Where Implemented | Rationale |
|---|---|---|
| **OKLCH Colours & Gradients** | `web/src/styles/tokens.css` | Warm neutral surface ramp (`L` 0.985–0.935 light, 0.145–0.262 dark) + 6 perceptually uniform strategy-family hues (`lexical`, `dense`, `hybrid`, `reranked`, `finetuned`, `routed`) + `in oklch` trust-heat & hero glow gradients. |
| **Alpha Borders & Luminous Dark Glow** | `.alpha-border*`, `--border-subtle/default/strong`, `--inner-glow` in `tokens.css` | Zero solid grey hex borders. Translucent OKLCH alpha borders adapt naturally across nested surfaces; dark mode uses soft luminous top inner borders (`inset 0 1px 0 var(--inner-glow)`). |
| **One Italic Serif Word in Headline** | `OverviewScreen.tsx`, `DesignSystemScreen.tsx` via `DecodeText` (`italicWord="trust"`) | `"Which RAG pipeline deserves your *trust*?"` — only `"trust"` renders in *Instrument Serif* italic while UI copy stays crisp *Inter* and numeric tables use *JetBrains Mono* (`tabular-nums`). |
| **Evidence Found vs. Missed** | `EvidenceBadge` in `Primitives.tsx`, `ChunkingLabScreen.tsx`, `QueryInspectorScreen.tsx` | Colour-blind safe: found evidence is bright/solid emerald + `CheckCircle2`; missed/split evidence pairs dim crimson diagonal hatch (`.evidence-missed-hatch`) + `XCircle`. |
| **Matched Icon Weights** | `Icon.tsx` (`strokeWidth={1.75}`, sizes `16 | 20 | 24` only) | Enforces uniform visual weight across every navigation tab, chip, button, and badge. |

## 2. Motion & Interaction Craft

| Technique | Where Implemented | Rationale |
|---|---|---|
| **Dark Mode Wipe (Mandatory)** | `web/index.html` (zero-FOUC boot script) + `web/src/lib/theme.ts` (`toggleThemeWithWipe`) + `AppShell.tsx` | Uses `document.startViewTransition` expanding a circular `clip-path` from the exact `(cx, cy)` center of the theme toggle to the farthest viewport corner over 650ms (`cubic-bezier(0.4, 0, 0.2, 1)`). Respects `prefers-color-scheme` initially, persists to `localStorage`, and gracefully degrades to a 150ms fade under unsupported browsers or `prefers-reduced-motion`. |
| **Crossfade / Blurred Icon Swaps** | `<SwapIcon />` in `Icon.tsx`, used in theme toggle, help menu, bookmarks, rank-delta arrows, expand chevrons, and stage-focus toggle | Smooth 220ms `opacity 0→1`, `scale 0.85→1`, `blur(6px)→0` transition signals state changes without jarring icon pop-in. |
| **Text Decode** | `<DecodeText />` on hero headline, screen titles, and Overview stat strip | 700–900ms `requestAnimationFrame` left-to-right scramble inside fixed/tabular containers; exposes the final text via `aria-label` and disables automatically under `prefers-reduced-motion`. |
| **Reveal with Masks** | `<MaskReveal />` (`clip-path: inset(...)`) on cards, chunk previews, and router predictions | Soft directional reveal under 340ms avoids harsh layout jumps. |
| **Masked Edges** | `<MaskedScroller />` (`.masked-scroll-y`, `.masked-scroll-x`) on Arena leaderboard, Query Inspector list & columns, Chunking viewer, Faithfulness samples, and top nav bar | Visual cue indicating overflow without heavy scrollbars. |
| **Tap Pill → Skeleton → Handoff** | `ArenaScreen.tsx` (`triggerDatasetChange`) + `PillGroup` (`layoutId` spring indicator) | Sliding indicator moves instantaneously (< 16ms); brief 170ms skeleton transitions with crossfade + 4px blur handoff into real rows (total < 370ms, within Doherty Threshold). |
| **Expand the Same Element** | `ArenaScreen.tsx` (in-place 2-pipeline head-to-head comparison card) & `QueryInspectorScreen.tsx` (in-place expanding chunk cards with matched terms & snippet) | Preserves spatial continuity without jarring full-screen modals. |
| **Button to Progress** | `<ProgressButton />` in `ArenaScreen.tsx` (`Replay tournament`) & `RouterLabScreen.tsx` (`Predict best strategy`) | Morphs the trigger button into its own progress fill and completion badge. |
| **Rubber Band Past the Edge** | `<RubberSlider />` in `ChunkingLabScreen.tsx` & `RouterLabScreen.tsx`, plus elastic `dragElastic={0.35}` swipe cards in `QueryInspectorScreen.tsx` | Tactile spring resistance when dragging beyond slider bounds or swipe thresholds. |
| **Stage the Focus** | `QueryInspectorScreen.tsx` (`Inspect failure` button, `Esc` to exit) | Dims and blurs (`opacity: 0.20; blur(3px)`) the query list and unaffected pipeline columns so attention locks onto the exact stage where gold evidence was lost. |
| **Swipe Actions + Pulse to Confirm** | `SwipeQueryRow` & `<PulseConfirm />` in `QueryInspectorScreen.tsx` | Drag right to bookmark (emitting an expanding OKLCH confirmation ring), drag left to reveal `Add note` and `Dismiss` — paired with explicit keyboard/click buttons for non-touch users. |
| **Hold to Confirm** | `<HoldButton />` in `NotebookScreen.tsx` (`Hold to clear all`) & `DesignSystemScreen.tsx` | Prevents accidental destruction of local research notes; supports pointer press AND keyboard Space/Enter hold. |
| **Origin-Aware Menu** | `<OriginPopover />` in `AppShell.tsx` (`?` Help menu) & `QueryInspectorScreen.tsx` (Copy link / Export JSON) | Computes `transform-origin` from the trigger button's bounding rect so menus bloom naturally from the click point. |

## 3. UX Laws & Accessibility Audit

- **Fitts's Law**: All primary `Button`, `IconButton`, `ProgressButton`, `HoldButton`, `Input`, `RubberSlider`, and mobile bottom navigation tabs maintain `>= 44px` height/touch targets; mobile nav sits directly in bottom thumb reach.
- **Hick's Law**: Overview caps primary actions to **3** (`Enter the Arena`, `Inspect a Query`, `Explore Trade-Offs`); progressive disclosure keeps chunk details, head-to-head comparisons, and ablation sub-tabs hidden until requested.
- **Doherty Threshold**: Sliding pills respond in `< 16ms`, pill-to-content handoffs complete in `< 370ms`, TanStack Query caches responses for instant tab revisits, and `@tanstack/react-virtual` virtualizes query lists.
- **Accessibility**:
  - Skip-to-content link (`#main-content`) and full keyboard navigation (`Tab`, `Enter`/`Space`, `Escape` for popovers and Stage-the-Focus).
  - High-contrast WCAG AA OKLCH ink/surface pairings in both light and dark themes; strategy families and evidence states never rely on colour alone (paired with distinct icons and diagonal hatching).
  - Accessible `aria-label` descriptions on decoded text, leaderboard tables, and the D3 SVG rank-flow diagram.
  - Complete `prefers-reduced-motion` compliance in CSS and JS (disables View Transition wipe, text decode scramble, and spring motion).
- **Responsive Breakpoints Verified**: `360px` / `390px` (mobile bottom tab bar), `768px` (tablet), and `1280px` / `1440px` (desktop).
