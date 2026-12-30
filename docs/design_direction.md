# RAG Arena UI v2 — Design Direction & Reference Synthesis

## 1. Visual & Structural Direction

RAG Arena UI v2 adopts a **laboratory-instrument / technical schematic** visual system designed for information retrieval engineers and ML researchers comparing pipelines across 5 public benchmarks (3,643 test queries).

- **Asymmetric editorial grid**: Replaces uniform card grids with a 12-column technical layout: a wide left margin gutter for figure numbers (`Fig. 1`), sidenotes, and scope indicators, a primary content column, and an optional right rail for passage inspection or parameter readouts.
- **Surfaces & rules**:
  - **Paper theme (dimmer = 0)**: Warm off-white drafting paper (`oklch(0.975 0.008 88)`) with fine procedural SVG grain (`opacity: 0.03`), flat fills, solid `1px` hairline rules (`--rule`, `--rule-strong`), zero glass blur panels, and near-zero drop shadows.
  - **Slate theme (dimmer = 1)**: Deep slate (`oklch(0.165 0.015 245)`) with crisp hairline rules and restrained phosphor-style signal accents.
  - **Continuous Theme Dimmer (F5)**: A top-bar light-level slider smoothly interpolates OKLCH surface lightness while applying a contrast-clamped transfer curve through the mid-range (`0.38–0.62` switches ink polarity cleanly and avoids low-contrast grey-on-grey) so WCAG AA contrast (`>= 4.5:1` body text, `>= 3:1` UI rules/controls) holds at every dimmer position. Clicking either endpoint snaps cleanly to Paper or Slate.
- **Colour & redundant encoding**: Primarily ink-on-paper neutrals, one signal colour (`--signal-found`) for gold evidence, and six restrained pen colours for strategy families (`lexical`, `dense`, `hybrid`, `reranked`, `finetuned`, `routed`). Every chart and badge pairs colour with a second channel: marker shape (`circle`, `square`, `diamond`, `triangle`, `cross`, `plus`), line dash style (`solid`, `dashed`, `dotted`), or SVG hatch pattern.
- **Typography (all SIL OFL via Google Fonts with system fallbacks)**:
  - Display & headings: **Bricolage Grotesque** (regular/semibold, no italic-word gimmick).
  - Body copy: **Public Sans** (neutral technical readability).
  - IDs, code, axes, shortcut keycaps: **IBM Plex Mono** (`tabular-nums`).
  - Uncertainty numerals (F7): **Roboto Flex** (variable `wght` 300–800 and `wdth` 75–115 axes): narrow 95% confidence intervals render heavier and tighter; wider CIs render lighter and more open, paired with an inline whisker bar and full numeric CI text.
- **Icons**: Replaces `lucide-react` with **`@phosphor-icons/react`** (`regular` weight for navigation/controls, `duotone` for schematic indicators) for a distinct technical line style.
- **Motion & Stop-Motion contract**: Short, mechanical linear/ease-out settles (`<= 160ms`), zero spring bounce, always interruptible. A persistent top-bar **Stop motion** toggle (auto-enabled under `prefers-reduced-motion`) freezes all canvas/transition animation and displays static equivalents (tables or still frames).

---

## 2. Reference Research Takeaways & Risks Avoided

Five public technical interfaces were inspected directly via browser session to ground layout, interaction, and accessibility decisions (no code or assets copied):

| Public Reference | What We Adopted for RAG Arena | Pitfalls Observed & Mitigations Built In |
|---|---|---|
| **Explorable Explanations** (`worrydream.com`) | Inline dotted-underline scrubbable numbers directly inside analytical prose (`<Scrub />`) paired with reactive updates and right-margin notes. | Fixed-width cards overflowed at 970px and scrubbable spans lacked keyboard/ARIA roles. Our `<Scrub />` uses `role="spinbutton"`, `tabindex="0"`, `aria-valuenow/min/max`, `aria-live="polite"`, Arrow/Shift-Arrow stepping, and double-click numeric entry inside fluid grids. |
| **Distill** (`distill.pub/2017/momentum`) | Editorial paper column with left/right caption/sidenote gutters, 1px hairline horizontal metadata dividers, numbered figures (`Fig. N`), notched optimal-parameter markers, and inline legend swatches. | Wide diagrams clipped horizontally and shadow-DOM sliders were invisible to assistive tech. All figures scale via responsive `viewBox` + overflow guards, and all controls are native accessible DOM elements. |
| **Observable Plot** (`observablehq.com/plot/marks/contour`) | Outward tick-marked axes, hairline contour isolines (`d3-contour`), top-left horizontal legend bars with extended tick rules, and `Ctrl+K` shortcut badge in the top bar. | Rendered `<svg>` plots lacked `role` and `aria-label`. Every RAG Arena chart includes `role="img"`, a descriptive `aria-label`, a `<figcaption>`, and a static data-table view. |
| **tldraw** (`tldraw.com`) | Crisp floating hairline tool/zoom chrome at canvas corners (`-`, `100%`, `+`, zoom-to-fit), collapsible corner minimap, and single-key tool shortcuts for the Investigation Board. | Multi-second blank SPA hydration. Our board boots immediately from local Zustand state and provides a one-click keyboard-accessible **List View** alternative. |
| **Linear** (`linear.app`) | `Ctrl+K` command palette structured as `role="dialog"` + `combobox` (`textbox` + grouped `listbox` options + `Escape`), compact hairline-divided rows, monospace IDs, and keycap shortcut hints (`j/k`, `Space`, `1-9`, `?`). | Low-contrast dark-on-dark secondary ink. We verify AA foreground contrast across both Slate and mid-dimmer positions. |

---

## 3. Retired v1 Patterns (Removed Completely)

The following v1 patterns and components are deleted from `/web/src` and not reintroduced in any disguised form:
`DecodeText` (glyph scramble), `MaskReveal` / `MaskedScroller` (clip-path & mask-image edge fades), `SwapIcon` (blurred icon crossfade), `RubberSlider` (rubber-band overscroll), `ProgressButton` (button-to-progress morph), `HoldButton` (hold-to-confirm; replaced by undo toast with countdown), `PulseConfirm` (pulse rings), `OriginPopover` (origin-scaled menu), circular View Transitions Dark Mode Wipe (`toggleThemeWithWipe`), swipe-as-primary-action rows, Stage-the-Focus dim-and-blur, expanding-the-same-card as the primary detail pattern, alpha-border card stacks, soft OKLCH hero/surface gradients, one italic serif headline word, and pill → skeleton → handoff transitions.

---

## 4. Feature Plan & Screen Mapping

### Tier 1 (Required, All Shipped & Tested)
- **F1 `<Scrub />`**: Pointer-capture horizontal drag + keyboard Arrow/Shift-Arrow + double-click input + `aria-live`, snapping to evaluated values in `/results` (with previous-value ghost trail on charts; any interpolated value visibly dashed and labelled `"estimated"`).
- **F2 Command Palette & Keyboard Nav**: `Ctrl+K` / `/` fuzzy command menu (pages, datasets, metrics, pipelines, queries, action commands like `"compare bm25 hybrid on fiqa"`, `"set metric ndcg@10"`, `"export board"`), `j`/`k` row navigation, `Space` anchored peek panel, `1-9` pipeline selection, `?` shortcut sheet, plus visible touch button.
- **F3 Rank River (Query Inspector)**: HTML5 Canvas alluvial/strand flow (`BM25 → Dense → Fusion → Rerank → Final Context`) with gold strands highlighted, `"dropped here"` markers for lost evidence, time scrubber replay, click-to-inspect side panel, and static rank-by-stage table fallback.
- **F4 Quality Landscape (Trade-offs & Chunking Lab)**: `d3-contour` isolines over 2D parameter grids (`chunk_size × overlap`, `fusion_alpha × top_k`) with evaluated grid dots, dashed `"estimated"` interpolation contours, draggable coordinate probe showing nearest evaluated config + CI, and Pareto ridge line.
- **F5 Theme Dimmer**: Continuous Paper ↔ Slate OKLCH slider in top bar with AA-clamped midpoint, keyboard arrow stepping, endpoint snap clicks, system-preference boot (zero FOUC), and `localStorage` persistence.
- **F6 Scrollytelling Overview**: Sticky schematic visual driven by 7 factual steps generated directly from `/results` (`/story` endpoint), using `IntersectionObserver` + CSS scroll support, inline `<Scrub />` controls, `"Skip to data"` link, and static readable mode under Stop Motion.
- **F7 Uncertainty Typography**: `<MetricValue />` rendered in variable `Roboto Flex` where 95% CI width modulates `wght` and `wdth` + compact whisker bar + legend + screen-reader full CI string.
- **F8 Investigation Board** (replaces Notebook): Pan/zoom canvas where users pin cards (queries, pipelines, chunks, notes), drag and wire connector lines with labels, minimap, zoom-to-fit, keyboard **List View** toggle, `localStorage` persistence, Markdown/JSON/PNG export, and **Undo Toast with countdown** on clear.

### Tier 2 (Shipped if Tier 1 is Stable)
- **F9 Pipeline Constellation (Arena secondary view)**: Seeded 2D MDS projection of per-query nDCG@10 vectors across 3,643 test queries; nearest-neighbour links on hover; win/loss query breakdown on select; explicit note that axes carry no intrinsic meaning.
- **F10 Pipeline Rail Builder**: Horizontal schematic rail snapping `chunker → retriever → fusion → reranker → k` into slots; displays measured grid result (CI + latency) or `"not evaluated"`, plus live execution when local data exists.
- **F11 Loupe Compare (Query Inspector)**: Draggable / Left-Right-arrow split divider comparing Pipeline A vs Pipeline B rankings with added/removed/moved badges.
- **F12 Latency Flame View (Query Inspector)**: Stacked horizontal stage timeline (`encode`, `search`, `fuse`, `rerank`, `read`) with brush-to-zoom.
- **F13 Global Crossfilter**: Linked-brushing store (`useCrossfilterStore`) synchronizing selections across landscape, Pareto, constellation, and histograms with a removable **Scope Strip** showing active filters and query count.
