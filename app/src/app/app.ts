// The app shell: top bar, course tree, diagram, step timeline and the
// right-hand panels. Routes are `#/<lesson-id>/<step>`.

import { createStage } from '../engine';
import { esc } from '../engine/measure';
import { type Lesson, allLessons, getLesson, isWritten, locate, roadmap, totalLessons } from '../course';
import { highlightLine } from './highlight';
import { hideInterview, hidePractice } from './reveal';

const DONE_KEY = 'airoadmap:done';
const THEME_KEY = 'airoadmap:theme';

const icon = {
  menu: '<svg viewBox="0 0 24 24"><path d="M4 7h16M4 12h16M4 17h16"/></svg>',
  search: '<svg viewBox="0 0 24 24"><circle cx="11" cy="11" r="6.5"/><path d="m16 16 4 4"/></svg>',
  moon: '<svg viewBox="0 0 24 24"><path d="M20 14.5A8 8 0 1 1 9.5 4a6.5 6.5 0 0 0 10.5 10.5z"/></svg>',
  sun: '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M2 12h2M20 12h2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>',
  chev: '<svg viewBox="0 0 24 24"><path d="m9 6 6 6-6 6"/></svg>',
  left: '<svg viewBox="0 0 24 24"><path d="M19 12H5M11 6l-6 6 6 6"/></svg>',
  right: '<svg viewBox="0 0 24 24"><path d="M5 12h14M13 6l6 6-6 6"/></svg>',
  check: '<svg viewBox="0 0 24 24"><path d="m5 12.5 4.5 4.5L19 7.5"/></svg>',
  code: '<svg viewBox="0 0 24 24"><path d="m8 7-5 5 5 5M16 7l5 5-5 5"/></svg>',
  list: '<svg viewBox="0 0 24 24"><path d="M9 6h11M9 12h11M9 18h11M4.5 6h.01M4.5 12h.01M4.5 18h.01"/></svg>',
  bulb: '<svg viewBox="0 0 24 24"><path d="M9 18h6M10 21h4M12 3a6 6 0 0 0-3.5 10.9c.6.5 1 1.2 1 2V16h5v-.1c0-.8.4-1.5 1-2A6 6 0 0 0 12 3z"/></svg>',
};

function loadDone(): Set<string> {
  try { return new Set(JSON.parse(localStorage.getItem(DONE_KEY) ?? '[]')); } catch { return new Set(); }
}

export function mountApp(root: HTMLElement) {
  const done = loadDone();
  const open = new Set<string>();
  let query = '';
  let current: { id: string; lesson: Lesson; step: number } | null = null;

  root.innerHTML = `
    <header class="top">
      <button class="icon-btn top-menu" data-act="menu" aria-label="Open the course list">${icon.menu}</button>
      <a class="brand" href="#/"><span class="brand-mark"><i></i><i></i><i></i></span><span>AI Roadmap <b>Lab</b></span></a>
      <label class="search">${icon.search}<input type="search" placeholder="Search topics…" aria-label="Search topics"/><kbd>⌘K</kbd></label>
      <button class="icon-btn" data-act="theme" aria-label="Switch theme"></button>
    </header>
    <div class="shell">
      <div class="scrim" data-act="menu-close"></div>
      <aside class="side" aria-label="Course">
        <div class="side-head"><span>Course</span><small>${totalLessons} lessons</small></div>
        <nav class="tree"></nav>
        <div class="side-foot">
          <span>Progress</span><div class="bar"><i></i></div><b class="bar-count"></b>
        </div>
      </aside>
      <main class="center">
        <div class="lesson-head">
          <h1 class="lesson-title"></h1>
          <div class="lesson-where"><span class="where-sec"></span><small class="where-pos"></small></div>
        </div>
        <section class="stage-card"><div class="stage-host"></div><div class="view-host" hidden></div></section>
        <nav class="steps" aria-label="Steps in this lesson">
          <div class="steps-head">
            <span>In this lesson</span>
            <span class="steps-keys"><kbd>←</kbd><kbd>→</kbd> to step</span>
            <b class="steps-count"></b>
          </div>
          <div class="steps-row">
            <button class="icon-btn sm" data-act="prev" aria-label="Previous step">${icon.left}</button>
            <ol class="steps-track"></ol>
            <button class="icon-btn sm" data-act="next" aria-label="Next step">${icon.right}</button>
          </div>
        </nav>
      </main>
      <aside class="panel">
        <section class="card step-card" aria-live="polite"></section>
        <section class="card code-card">
          <h3>${icon.code}Code <small class="code-lang">Python</small></h3>
          <pre class="code"></pre>
        </section>
        <section class="card facts-card">
          <h3>${icon.list}<span class="facts-title">Key facts</span></h3>
          <ul class="facts"></ul>
          <p class="facts-foot"></p>
        </section>
      </aside>
    </div>`;

  const $ = <T extends HTMLElement>(sel: string) => root.querySelector<T>(sel)!;
  const stage = createStage($('.stage-host'), { label: 'Lesson diagram' });

  // ------------------------------------------------------------ theme
  function setTheme(theme: string, save = true) {
    document.documentElement.dataset.theme = theme;
    $('[data-act="theme"]').innerHTML = theme === 'dark' ? icon.sun : icon.moon;
    if (save) try { localStorage.setItem(THEME_KEY, theme); } catch { /* private mode */ }
  }
  setTheme(document.documentElement.dataset.theme === 'dark' ? 'dark' : 'light', false);

  // ------------------------------------------------------------ sidebar
  function renderTree() {
    const q = query.trim().toLowerCase();
    const html = roadmap.map((sec) => {
      const lessons = q ? sec.lessons.filter((l) => l.title.toLowerCase().includes(q) || sec.title.toLowerCase().includes(q)) : sec.lessons;
      if (q && lessons.length === 0) return '';
      const isOpen = q !== '' || open.has(sec.id);
      const count = sec.lessons.filter((l) => done.has(l.id)).length;
      const items = lessons.map((l) => {
        const state = done.has(l.id) ? 'is-done' : isWritten(l.id) ? 'is-ready' : 'is-planned';
        const active = current?.id === l.id ? ' is-active' : '';
        return `<li><a class="tree-lesson ${state}${active}" href="#/${l.id}/1"${active ? ' aria-current="page"' : ''}>
          <span class="dot">${done.has(l.id) ? icon.check : ''}</span>${esc(l.title)}</a></li>`;
      }).join('');
      return `<div class="tree-sec${isOpen ? ' is-open' : ''}">
        <button class="tree-row" data-sec="${sec.id}" aria-expanded="${isOpen}">
          <span class="chev">${icon.chev}</span><span class="num">${sec.id}</span><span class="name">${esc(sec.title)}</span>
          <small>${count}/${sec.lessons.length}</small>
        </button>
        <ul>${items}</ul>
      </div>`;
    }).join('');
    $('.tree').innerHTML = html || '<p class="tree-empty">No topics match.</p>';
    const pct = (done.size / totalLessons) * 100;
    $('.bar i').style.width = `${pct}%`;
    $('.bar-count').textContent = `${done.size} / ${totalLessons}`;
  }

  // ------------------------------------------------------------ lesson
  function show(id: string, stepNo: number) {
    const at = locate(id) ?? allLessons[0];
    const lesson = getLesson(at.ref.id);
    const step = Math.max(0, Math.min(lesson.steps.length - 1, stepNo - 1));
    const changedLesson = current?.id !== at.ref.id;
    current = { id: at.ref.id, lesson, step };
    const s = lesson.steps[step];

    if (changedLesson) {
      open.add(at.section.id);
      stage.show({ actors: {} }, { instant: true });
      document.title = `${at.ref.title} · AI Roadmap Lab`;
      $('.lesson-title').textContent = at.ref.title;
      $('.where-sec').innerHTML = `<b>${at.section.id}</b>${esc(at.section.title)}`;
      $('.where-pos').textContent = `Lesson ${at.index + 1} of ${at.section.lessons.length}`;
      renderCode(lesson);
      $('.facts-title').textContent = lesson.factsTitle ?? 'Key facts';
      $('.facts-foot').textContent = lesson.factsFoot ?? '';
    }
    const view = $('.view-host');
    if (s.view) {
      $('.stage-host').hidden = true;
      view.hidden = false;
      let html = s.view();
      if (s.kind === 'Interview') html = hideInterview(html);
      if (s.kind === 'Practice') html = hidePractice(html, at.ref.id);
      view.innerHTML = `<div class="dv">${html}</div>`;
      if (s.kind === 'Practice') {
        // Columns with no exercise cards hold the worked solutions: hide them too.
        view.querySelectorAll<HTMLElement>('.dv-row > .dv-col').forEach((c) => {
          if (!c.querySelector('.callout') && !c.closest('.sol-all')) { c.classList.add('sol-all'); c.hidden = true; }
        });
      }
      view.scrollTop = 0;
    } else {
      view.hidden = true;
      view.innerHTML = '';
      $('.stage-host').hidden = false;
      stage.show(s.scene ? s.scene() : { actors: {} });
    }

    // Step card
    const next = lesson.steps[step + 1];
    const nextLesson = allLessons[at.order + 1];
    const nextLabel = next ? `Next: ${esc(next.label)}` : nextLesson ? `Next lesson: ${esc(nextLesson.ref.title)}` : 'Course complete';
    $('.step-card').innerHTML = `
      <div class="step-top"><span>Step ${step + 1} / ${lesson.steps.length}</span><em>${esc(s.kind)}</em></div>
      <h2>${esc(s.title)}</h2>
      ${s.body.map((p) => `<p>${p}</p>`).join('')}
      ${s.plain?.length ? `<div class="plain"><b>In plain words</b>${s.plain.map((w) => `<dl>
        <dt>${esc(w.term)}</dt>
        <dd><span>Means</span><div>${w.means}</div></dd><dd><span>Everyday</span><div>${w.everyday}</div></dd><dd><span>In AI</span><div>${w.ai}</div></dd></dl>`).join('')}</div>` : ''}
      ${s.example ? `<div class="example"><b>${esc(s.example.title ?? 'Worked example')}</b><ol>${s.example.steps.map((x) => `<li>${x}</li>`).join('')}</ol></div>` : ''}
      ${s.note ? `<div class="note"><span class="note-ico">${icon.bulb}</span><div><b>${esc(s.note.title)}</b><p>${s.note.text}</p></div></div>` : ''}
      <div class="step-nav">
        <button class="btn" data-act="prev"${step === 0 ? ' disabled' : ''}>${icon.left}Back</button>
        <button class="btn btn-primary" data-act="next"${!next && !nextLesson ? ' disabled' : ''}><span>${nextLabel}</span>${icon.right}</button>
      </div>`;

    // Code lines
    const hot = new Set(s.lines ?? []);
    const mask = s.kind === 'Practice';
    root.querySelectorAll<HTMLElement>('.code .ln').forEach((el, i) => {
      el.classList.toggle('is-hot', hot.has(i + 1));
      // The practice solutions in the code panel stay blurred until revealed.
      el.classList.toggle('is-masked', mask && hot.has(i + 1));
    });
    const first = root.querySelector<HTMLElement>('.code .ln.is-hot');
    if (first) {
      const box = $('.code');
      box.scrollTo({ top: Math.max(0, first.offsetTop - box.clientHeight / 3), behavior: 'smooth' });
    }

    // Facts
    const facts = s.facts ?? [];
    $('.facts-card').hidden = facts.length === 0;
    $('.facts').innerHTML = facts.map((f) => `<li class="${f.hot ? 'is-hot' : ''}">
      <span>${esc(f.label)}${f.hint ? ` <small>${esc(f.hint)}</small>` : ''}</span><b>${esc(f.value)}</b></li>`).join('');

    // Timeline
    $('.steps-count').textContent = `Step ${step + 1} of ${lesson.steps.length}`;
    $('.steps-track').innerHTML = lesson.steps.map((st, i) => `<li>
      <a class="${i === step ? 'is-on' : i < step ? 'is-done' : ''}" href="#/${at.ref.id}/${i + 1}"${i === step ? ' aria-current="step"' : ''}>
        <span>${i + 1}</span>${esc(st.label)}</a></li>`).join('');
    root.querySelector('.steps-track .is-on')?.scrollIntoView({ block: 'nearest', inline: 'center', behavior: 'smooth' });
    root.querySelectorAll<HTMLButtonElement>('.steps-row [data-act]').forEach((b) => {
      b.disabled = b.dataset.act === 'prev' ? step === 0 : step === lesson.steps.length - 1;
    });

    // Finishing the last step of a written lesson marks it done.
    if (step === lesson.steps.length - 1 && isWritten(at.ref.id) && !done.has(at.ref.id)) {
      done.add(at.ref.id);
      try { localStorage.setItem(DONE_KEY, JSON.stringify([...done])); } catch { /* private mode */ }
    }
    renderTree();
    if (changedLesson) root.querySelector('.tree-lesson.is-active')?.scrollIntoView({ block: 'nearest' });
  }

  function renderCode(lesson: Lesson) {
    $('.code-card').hidden = !lesson.code;
    const lang = lesson.lang ?? 'python';
    $('.code-lang').textContent = lang === 'sql' ? 'SQL' : lang === 'bash' ? 'Shell' : 'Python';
    $('.code').innerHTML = (lesson.code ?? '').split('\n')
      .map((line, i) => `<span class="ln"><i>${i + 1}</i>${highlightLine(line, lang) || ' '}</span>`).join('');
  }

  // ------------------------------------------------------------ routing
  function route() {
    const [, id = '', n = '1'] = location.hash.split('/');
    if (!id || !locate(id)) {
      const first = allLessons.find((l) => isWritten(l.ref.id)) ?? allLessons[0];
      history.replaceState(null, '', `#/${first.ref.id}/1`);
      return show(first.ref.id, 1);
    }
    show(id, Number(n) || 1);
    menu(false);
  }

  function go(delta: number) {
    if (!current) return;
    const n = current.step + delta;
    if (n >= 0 && n < current.lesson.steps.length) location.hash = `#/${current.id}/${n + 1}`;
    else if (delta > 0) {
      const at = locate(current.id);
      const nextLesson = at && allLessons[at.order + 1];
      if (nextLesson) location.hash = `#/${nextLesson.ref.id}/1`;
    }
  }

  // ------------------------------------------------------------ hidden answers
  function setOpen(b: HTMLButtonElement, on: boolean) {
    b.setAttribute('aria-expanded', String(on));
    b.textContent = on ? (b.dataset.show ?? '').replace(/^Show/, 'Hide') : b.dataset.show ?? '';
  }

  function reveal(b: HTMLButtonElement) {
    const body = b.nextElementSibling as HTMLElement | null;
    if (!body?.classList.contains('reveal-body')) return;
    const on = body.hasAttribute('hidden');
    body.hidden = !on;
    setOpen(b, on);
  }

  function revealAll(b: HTMLButtonElement) {
    const on = b.getAttribute('aria-expanded') !== 'true';
    setOpen(b, on);
    const view = $('.view-host');
    view.querySelectorAll<HTMLElement>('.sol-all').forEach((el) => { el.hidden = !on; });
    view.querySelectorAll<HTMLButtonElement>('.reveal-btn[data-act="reveal"]').forEach((x) => {
      const body = x.nextElementSibling as HTMLElement | null;
      if (body?.classList.contains('reveal-body')) { body.hidden = !on; setOpen(x, on); }
    });
    if (current?.lesson.steps[current.step].kind === 'Practice') {
      root.querySelectorAll<HTMLElement>('.code .ln.is-hot').forEach((el) => el.classList.toggle('is-masked', !on));
    }
  }

  function menu(on: boolean) {
    root.classList.toggle('menu-open', on);
  }

  // ------------------------------------------------------------ events
  root.addEventListener('click', (e) => {
    const t = e.target as HTMLElement;
    const sec = t.closest<HTMLElement>('[data-sec]')?.dataset.sec;
    if (sec) {
      if (open.has(sec)) open.delete(sec); else open.add(sec);
      return renderTree();
    }
    const act = t.closest<HTMLButtonElement>('[data-act]');
    if (!act || act.disabled) return;
    switch (act.dataset.act) {
      case 'next': return go(1);
      case 'prev': return go(-1);
      case 'theme': return setTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark');
      case 'menu': return menu(!root.classList.contains('menu-open'));
      case 'menu-close': return menu(false);
      case 'reveal': return reveal(act);
      case 'reveal-all': return revealAll(act);
    }
  });

  const input = $<HTMLInputElement>('.search input');
  input.addEventListener('input', () => { query = input.value; renderTree(); });

  document.addEventListener('keydown', (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
      e.preventDefault();
      input.focus();
      input.select();
      return;
    }
    const typing = (e.target as HTMLElement).closest('input, textarea, [contenteditable]');
    if (typing || e.altKey || e.metaKey || e.ctrlKey) return;
    if (e.key === 'ArrowRight') go(1);
    if (e.key === 'ArrowLeft') go(-1);
    if (e.key === 'Escape') menu(false);
  });

  window.addEventListener('hashchange', route);
  route();
}
