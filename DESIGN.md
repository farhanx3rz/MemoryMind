---
name: MemoryMind Archival Index
version: 1.0.0
colors:
  light:
    background: "#F7F6F3"
    card: "#FFFFFF"
    popover: "#FFFFFF"
    secondary: "#EFECE6"
    muted: "#EFECE6"
    accent: "#EAE6DE"
    foreground: "#181715"
    muted_foreground: "#635E56"
    primary: "#3740A8"
    primary_foreground: "#FFFFFF"
    primary_active: "#2D358F"
    border: "#E4E0D8"
    input: "#DDD8CE"
    ring: "#3740A8"
    destructive: "#C4342B"
    destructive_foreground: "#FFFFFF"
    status_ok: "#1E7A4C"
    status_ok_bg: "#EBF6F0"
    status_warn: "#A85D0A"
    status_warn_bg: "#FDF5E9"
    status_err: "#C4342B"
    status_err_bg: "#FCECEB"
    citation_bg: "#EEF0FA"
    citation_border: "#CBD1EE"
    citation_fg: "#2D358F"
  dark:
    background: "#141413"
    card: "#1B1B19"
    popover: "#1F1F1D"
    secondary: "#242421"
    muted: "#242421"
    accent: "#2B2A27"
    foreground: "#EEEDE9"
    muted_foreground: "#9B978E"
    primary: "#4F58C9"
    primary_foreground: "#FFFFFF"
    primary_active: "#424BB8"
    border: "rgba(238, 237, 233, 0.10)"
    input: "rgba(238, 237, 233, 0.14)"
    ring: "#818CF8"
    destructive: "#E5534B"
    destructive_foreground: "#FFFFFF"
    status_ok: "#4CC38A"
    status_ok_bg: "rgba(76, 195, 138, 0.12)"
    status_warn: "#E3A03B"
    status_warn_bg: "rgba(227, 160, 59, 0.12)"
    status_err: "#F06A63"
    status_err_bg: "rgba(240, 106, 99, 0.12)"
    citation_bg: "rgba(129, 140, 248, 0.14)"
    citation_border: "rgba(129, 140, 248, 0.30)"
    citation_fg: "#A5AEFF"
typography:
  sans: "Instrument Sans Variable"
  mono: "JetBrains Mono Variable"
  weights: [400, 500, 600]
rounded:
  sm: "4px"
  md: "6px"
  lg: "8px"
  xl: "12px"
  "2xl": "16px"
  "4xl": "9999px"
spacing:
  grid: 4
  scale: [4, 8, 12, 16, 20, 24, 32]
components:
  style: "base-nova"
  control_height_compact: "32px"
  control_height_default: "36px"
---

# MemoryMind Design System (`DESIGN.md`)

> Craft methodology: `unslop` by Damir Sokolovsky ([@heydamir](https://x.com/heydamir)), CC BY 4.0.

## 1. Direction

- **Product**: A personal browser memory and multi-source research synthesizer that captures webpages and PDFs and answers questions with inline grounded citations.
- **Character**: `calm, archival, exact`
- **World**: A researcher's reading desk and index-card archive -- warm archival paper in light mode, deep archival graphite in dark mode, paired with the deep indigo from `extension/icons/icon128.png` and `backend/app/pdf_generator.py`.
- **Moments**:
  1. **Streaming Grounded Answer & Citation Card Drawer** -- inline monospace `[1]` reference chips linked to tactile archival source index cards (`2px` indigo left bookmark bar when cited).
  2. **Research & PDF Synthesis Workbench** -- a clean two-column desktop workspace pairing a source/configuration rail with a live ingestion queue and multi-stage synthesis progress.
- **Signature**: Tabular monospace `[1]` reference numerals, a `2px` left-edge indigo bookmark accent on cited source cards, and a quiet live provider status dot in the header.

---

## 2. Colors

All chrome uses warm-paper / graphite neutrals with one deep indigo accent (`--primary`). Lavender surface washes, hue gradients, neon borders, and colored glows are removed.

| Role | Light (`:root`) | Dark (`.dark`) | Usage |
|---|---|---|---|
| Canvas (`--background`) | `#F7F6F3` | `#141413` | Page and popup floor |
| Surface (`--card`) | `#FFFFFF` | `#1B1B19` | Cards and panels |
| Popover (`--popover`) | `#FFFFFF` | `#1F1F1D` | Menus, dialogs, tooltips |
| Raised / Secondary (`--secondary`, `--muted`) | `#EFECE6` | `#242421` | Secondary buttons, subtle wells, skeleton |
| Hover Wash (`--accent`) | `#EAE6DE` | `#2B2A27` | Ghost hover, active row highlight |
| Primary Text (`--foreground`) | `#181715` | `#EEEDE9` | Headings, body copy, labels |
| Secondary / Muted Text (`--muted-foreground`) | `#635E56` | `#9B978E` | Meta, captions, icons (>= 4.5:1) |
| Primary Action (`--primary`) | `#3740A8` | `#4F58C9` | Primary CTA, active selection, cited accent |
| On Primary (`--primary-foreground`) | `#FFFFFF` | `#FFFFFF` | Text/icons on `--primary` (>= 4.5:1) |
| Primary Hover/Active (`--primary-active`) | `#2D358F` | `#424BB8` | Primary hover and pressed state |
| Hairline Border (`--border`) | `#E4E0D8` | `rgba(238,237,233,0.10)` | Card and divider hairlines |
| Input Border (`--input`) | `#DDD8CE` | `rgba(238,237,233,0.14)` | Inputs, textareas, selects |
| Focus Ring (`--ring`) | `#3740A8` | `#818CF8` | Keyboard focus ring |
| Destructive (`--destructive`) | `#C4342B` | `#E5534B` | Remove credentials, error actions |

---

## 3. Typography

Bundled offline via `@fontsource-variable/instrument-sans` and `@fontsource-variable/jetbrains-mono` for strict Chrome Manifest V3 CSP compliance (no external Google Fonts CDN).

- **Interface family**: `Instrument Sans Variable`, system-ui, sans-serif
- **Monospace family**: `JetBrains Mono Variable`, ui-monospace, monospace -- used exclusively for `[1]` citations, relevance scores, masked credentials, page/source counts, keyboard shortcuts, and progress percentages (`font-variant-numeric: tabular-nums`).
- **Weights**: `400` (body/meta), `500` (buttons, labels, active tabs, headings), `600` (rare emphasis only). Never `700`-`900`.
- **Casing**: Sentence case everywhere. No uppercase tracked (`tracking-wider`) form labels.

---

## 4. Spacing, Radii, Elevation & Motion

- **4px Grid**: All padding, margins, gaps, and heights use multiples of `4px` (`4`, `8`, `12`, `16`, `20`, `24`, `32`).
- **Control Heights**: Compact popup controls `32px` (`h-8`); desktop workbench / form controls `36px` (`h-9`).
- **Nested Radii**:
  - `sm` (`4px`): Citation chips, keycaps, small tags
  - `md` (`6px`): Menu items, inner list items
  - `lg` (`8px`): Buttons, inputs, selects, tabs
  - `xl` (`12px`): Cards, dialogs
  - `2xl` (`16px`): Feature containers, dropzones
  - `4xl` (`9999px`): Status dots, concept pills
- **Elevation**: Hairline-first. `--shadow-xs: 0 0 #0000`, `--shadow-sm: 0 1px 2px rgb(24 23 21 / 0.05)` in light mode; surface steps + hairlines in dark mode.
- **Motion**:
  - Single easing: `cubic-bezier(0.22, 1, 0.36, 1)`
  - Durations: `140ms` (hover/press/toggle), `180ms` (menus/views), `300ms` (entrances)
  - No `transition-all`. Transition only `color`, `background-color`, `border-color`, `opacity`, `transform`, `box-shadow`.
  - Progress indicators animate via `transform: scaleX(...)` (`origin-left`), never `width`.
  - Mandatory `@media (prefers-reduced-motion: reduce)` rule disables transitions and animations.

---

## 5. Icons & Copy

- **Icons**: `lucide-react` exclusively (`16px` / `18px`, `strokeWidth={1.5}`), inheriting secondary/muted text color. Zero emoji in interface chrome.
- **Copy**: Plain, specific, sentence case. Zero exclamation marks, zero hype words, zero `window.confirm()` dialogs (use `AlertDialog`).

---

## 6. Do's and Don'ts

- **Do** keep one primary action per view (`Ask` in Popup Main, `Generate report` in Research).
- **Do** bind every surface, border, and text role to semantic CSS tokens so Light and Dark modes work automatically.
- **Don't** use `@radix-ui/*` or `asChild`; use `@base-ui/react` (`render` prop) across all primitives.
- **Don't** add inline `<script>` tags or external URLs in MV3 extension HTML outputs.
