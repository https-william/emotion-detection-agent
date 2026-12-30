# DESIGN.md - Facial Emotion Detection Agent

## One-line definition of quality
A calibrated, zero-clutter computer vision studio that reads like a precision optical instrument and surfaces an interpreted emotion verdict within two seconds.

## Design read
- **Mode:** DevTools / Computer Vision Studio
- **Genre:** Data + Quiet
- **Palette:** Neutral Charcoal Dark (`#09090B` canvas, `#111114` primary surface, `#18181C` raised control, `rgba(255,255,255,0.12)` hairlines, `#F4F4F5` primary ink, `#A1A1AA` muted ink) with Architectural Stone Light parity (`#EEF0F3` canvas, `#FFFFFF` surface, `rgba(15,23,42,0.16)` hairlines). Single signal accent: Emerald `#10B981` (dark) / `#047857` (light).
- **Typography:** `Outfit` for headings and UI labels paired with `JetBrains Mono` (`font-variant-numeric: tabular-nums`) for confidence scores, coordinates, and model telemetry.
- **Shape scale:** `6px` status tags, `10px` buttons and inputs, `14px` studio panels. Flat `1px` hairlines, zero decorative gradients, zero glow blobs.
- **Motion:** Explicit GPU transitions (`transform`, `opacity`, `background-color`, `border-color`) at `160ms cubic-bezier(0.23, 1, 0.32, 1)`, tactile `scale(0.98)` press feedback, full `prefers-reduced-motion: reduce` support.
