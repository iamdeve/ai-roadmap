// Find code lines by their text, so a lesson's highlights survive edits to
// its code. `span(code, 'a', 'b')` gives every line from the first one that
// contains 'a' through the first later one that contains 'b'.

export function lineOf(code: string, needle: string, after = 0): number {
  const rows = code.split('\n');
  for (let i = after; i < rows.length; i += 1) if (rows[i].includes(needle)) return i + 1;
  throw new Error(`Code line not found: ${needle}`);
}

export function span(code: string, from: string, to?: string): number[] {
  const a = lineOf(code, from);
  const b = to ? lineOf(code, to, a - 1) : a;
  return Array.from({ length: b - a + 1 }, (_, i) => a + i);
}
