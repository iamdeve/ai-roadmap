// Hidden answers. Interview answers and practice solutions start hidden and
// open with a button, so the learner can try first. This works on the HTML a
// step's view() returns, so every lesson gets it without changes:
//  - Interview: each card "<strong>question</strong><br>answer" keeps the
//    question and hides the answer.
//  - Practice: each exercise card gets its own solution: the code under its
//    "# Pn" header in the practice code, the "Pn" lines of the Answers output,
//    and a written answer from ./answers when there is one. The full solution
//    code and output are hidden behind one button too.

import { ANSWERS } from './answers';

const CARD = /<p class="callout([^"]*)"([^>]*)><strong>([\s\S]*?)<\/strong>(?:<br>)?([\s\S]*?)<\/p>/g;
const TERM = /<div class="term( code-box)?"><div class="term-top">((?:<i><\/i>)*)<span>([\s\S]*?)<\/span><\/div><pre>([\s\S]*?)<\/pre><\/div>/g;

const text = (html: string) => html.replace(/<[^>]*>/g, '')
  .replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"').replace(/&#39;/g, "'").replace(/&amp;/g, '&');

const btn = (label: string, act = 'reveal') =>
  `<button type="button" class="reveal-btn" data-act="${act}" aria-expanded="false" data-show="${label}">${label}</button>`;

const allBar = (label: string) =>
  `<div class="reveal-bar">${btn(label, 'reveal-all')}</div>`;

/** Interview: hide every answer, keep the questions. */
export function hideInterview(html: string): string {
  let n = 0;
  const out = html.replace(CARD, (whole, cls: string, attrs: string, head: string, body: string) => {
    if (!body.trim()) return whole;
    n++;
    return `<p class="callout qa${cls}"${attrs}><strong>${head}</strong>${btn('Show answer')}<span class="reveal-body" hidden><br>${body}</span></p>`;
  });
  return n ? allBar('Show all answers') + out : out;
}

interface Parsed { code: Map<number, string[]>; out: Map<number, string[]> }

/** Split the practice code by "# Pn" headers and the output by "Pn" lines. */
function parseSolutions(html: string): Parsed {
  const code = new Map<number, string[]>();
  const out = new Map<number, string[]>();
  for (const m of html.matchAll(TERM)) {
    const isCode = Boolean(m[1]);
    if (isCode) {
      let at = 0;
      for (const line of m[4].split('\n')) {
        const h = /^\s*(?:#|--|\/\/)\s*P(\d+)\b/.exec(text(line));
        if (h) at = Number(h[1]);
        if (at) (code.get(at) ?? code.set(at, []).get(at)!).push(line);
      }
    } else {
      let at = 0;
      for (const span of m[4].match(/<span class="ol[^"]*">[\s\S]*?<\/span>/g) ?? []) {
        const t = text(span).trim();
        const h = /^(?:(?:#|--)\s*)?P(\d+)\b/.exec(t);
        if (h) at = Number(h[1]);
        if (at && t) (out.get(at) ?? out.set(at, []).get(at)!).push(span.replace(/^<span class="ol([^"]*)">/, '<span class="sol-ln$1">'));
      }
    }
  }
  for (const lines of code.values()) while (lines.length && !text(lines[lines.length - 1]).trim()) lines.pop();
  return { code, out };
}

/** Practice: a solution under each exercise, and the full solution behind one button. */
export function hidePractice(html: string, lessonId: string): string {
  const sol = parseSolutions(html);
  const written = ANSWERS[lessonId] ?? {};
  let hidTerms = false;
  let out = html.replace(CARD, (whole, cls: string, attrs: string, head: string, body: string) => {
    const label = text(head).trim();
    const num = /^P?(\d+)[.:]/.exec(label);
    const k = num ? Number(num[1]) : 0;
    const say = /say it out loud/i.test(label);
    if (/check yourself/i.test(label)) {
      return `<p class="callout${cls}"${attrs}><strong>${head}</strong>${btn('Show answers')}<span class="reveal-body" hidden><br>${body}</span></p>`;
    }
    const parts: string[] = [];
    const w = say ? written.say : written[k];
    if (w) parts.push(`<span class="sol-h">${say ? 'A possible answer' : 'Answer'}</span><span class="sol-txt">${w}</span>`);
    if (!say && k && sol.out.get(k)?.length) parts.push(`<span class="sol-h">Checked output</span><span class="sol-out">${sol.out.get(k)!.join('')}</span>`);
    if (!say && k && sol.code.get(k)?.length) parts.push(`<span class="sol-h">Solution code</span><span class="sol-code">${sol.code.get(k)!.join('\n')}</span>`);
    if (!parts.length) return whole;
    return `<p class="callout${cls}"${attrs}><strong>${head}</strong><br>${body}${btn(say ? 'Show a possible answer' : 'Show solution')}<span class="reveal-body sol" hidden>${parts.join('')}</span></p>`;
  });
  out = out.replace(TERM, (whole) => { hidTerms = true; return `<div class="sol-all" hidden>${whole}</div>`; });
  return hidTerms ? allBar('Show all solution code and answers') + out : out;
}

/** Cards the reveal could not give a solution (used by the build check). */
export function missingSolutions(html: string, lessonId: string): string[] {
  const done = hidePractice(html, lessonId);
  return [...done.matchAll(CARD)].filter((m) => !/reveal-btn/.test(m[0])).map((m) => text(m[3]));
}
