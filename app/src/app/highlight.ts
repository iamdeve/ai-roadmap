// A tiny Python / SQL / shell highlighter: enough for short lesson snippets.
import { esc } from '../engine/measure';
import type { Lang } from '../course/types';

const KEYWORDS = new Set([
  'and', 'as', 'assert', 'async', 'await', 'break', 'class', 'continue', 'def', 'del', 'elif', 'else', 'except',
  'False', 'finally', 'for', 'from', 'if', 'import', 'in', 'is', 'lambda', 'None', 'not', 'or', 'pass', 'raise',
  'return', 'True', 'try', 'while', 'with', 'yield',
]);

const SQL = new Set([
  'SELECT', 'FROM', 'WHERE', 'AND', 'OR', 'NOT', 'ORDER', 'BY', 'GROUP', 'LIMIT', 'DESC', 'ASC', 'AS', 'JOIN', 'LEFT',
  'ON', 'CREATE', 'TABLE', 'INDEX', 'INTEGER', 'TEXT', 'PRIMARY', 'KEY', 'NULL', 'IS', 'COUNT', 'AVG', 'ROUND', 'LIKE',
  'INSERT', 'INTO', 'VALUES', 'EXPLAIN', 'QUERY', 'PLAN',
]);

const TOKEN = /(#.*$|--.*$)|("""[\s\S]*?"""|'[^'\n]*'|"[^"\n]*")|(\b\d+(?:\.\d+)?\b)|([A-Za-z_]\w*)(\s*\()?|([^\w\s])/gm;

const BASH = new Set([
  'if', 'then', 'else', 'elif', 'fi', 'for', 'in', 'do', 'done', 'while', 'case', 'esac', 'function', 'export', 'sudo',
]);
// Shell: only # starts a comment (`--flag` is not a comment), and $ / - stay plain.
const TOKEN_BASH = /(#.*$)|('[^'\n]*'|"[^"\n]*")|(\b\d+(?:\.\d+)?\b)|([A-Za-z_][\w.-]*)()|([^\w\s])/gm;

export function highlightLine(line: string, lang: Lang = 'python'): string {
  let out = '';
  let last = 0;
  for (const m of line.matchAll(lang === 'bash' ? TOKEN_BASH : TOKEN)) {
    out += esc(line.slice(last, m.index));
    last = m.index + m[0].length;
    const [all, comment, str, num, word, call] = m;
    if (comment) out += `<span class="c-com">${esc(comment)}</span>`;
    else if (str) out += `<span class="c-str">${esc(str)}</span>`;
    else if (num) out += `<span class="c-num">${num}</span>`;
    else if (word) {
      const key = lang === 'sql' ? SQL.has(word) || KEYWORDS.has(word) : lang === 'bash' ? BASH.has(word) : KEYWORDS.has(word);
      // In shell, the first word of a line (the command) is coloured like a function name.
      const cmd = lang === 'bash' && !line.slice(0, m.index).trim().replace(/^\$\s*/, '');
      const cls = key ? 'c-key' : call || cmd ? 'c-fn' : '';
      out += cls ? `<span class="${cls}">${word}</span>` : word;
      if (call) out += esc(call);
    } else out += esc(all);
  }
  return out + esc(line.slice(last));
}
