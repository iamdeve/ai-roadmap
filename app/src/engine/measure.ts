// Text width for sizing labels before they are in the DOM.
let ctx: CanvasRenderingContext2D | null = null;

export const LABEL_FONT = '600 12px "Inter", ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif';

export function textWidth(text: string, font = LABEL_FONT): number {
  if (typeof document === 'undefined') return text.length * 7;
  ctx ??= document.createElement('canvas').getContext('2d');
  if (!ctx) return text.length * 7;
  ctx.font = font;
  return ctx.measureText(text).width;
}

export const esc = (s: string) =>
  s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
