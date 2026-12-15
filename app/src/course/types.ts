import type { SceneState } from '../engine';

/** Code languages the highlighter knows. */
export type Lang = 'python' | 'sql' | 'bash';

export interface LessonRef {
  id: string;
  title: string;
}

export interface Section {
  id: string;
  title: string;
  lessons: LessonRef[];
}

export interface Fact {
  label: string;
  value: string;
  hint?: string;
  /** Draw attention to this fact in this step. */
  hot?: boolean;
}

export interface Step {
  /** Short name for the step timeline. */
  label: string;
  /** Tag shown on the step card: Concept, Step, Result, … */
  kind: string;
  title: string;
  /** Paragraphs; may contain <strong>, <em>, <code>. */
  body: string[];
  note?: { title: string; text: string };
  /** 1-based code lines to highlight in this step. */
  lines?: number[];
  facts?: Fact[];
  /** Hard terms in plain words: one-sentence meaning, an everyday picture,
   *  and where AI uses it. Shown in the step card as an "In plain words" box. */
  plain?: { term: string; means: string; everyday: string; ai: string }[];
  /** A worked example, shown in the step card as numbered lines. */
  example?: { title?: string; steps: string[] };
  /** Flat 2D diagram (HTML). When set, it is shown instead of `scene`. */
  view?: () => string;
  /** Isometric scene; used when there is no `view`. */
  scene?: () => SceneState;
}

export interface Lesson {
  id: string;
  /** Code shown in the Code panel. */
  code?: string;
  /** Language of `code`; default 'python'. */
  lang?: Lang;
  factsTitle?: string;
  factsFoot?: string;
  steps: Step[];
}
