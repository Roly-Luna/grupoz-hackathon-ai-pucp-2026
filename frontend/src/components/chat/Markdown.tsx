/**
 * Minimal, safe markdown for the assistant's answers: paragraphs, line breaks, "-"/"*" and "1." lists, "#" headings
 * (shown as bold lines), **bold**, *italic* and `code`. Everything is rendered as React text nodes: no raw HTML.
 */

import { Fragment, type ReactNode } from 'react';
import s from './ChatPanel.module.css';

const INLINE = /(\*\*[^*]+\*\*|__[^_]+__|`[^`]+`|\*[^*\s][^*]*\*)/g;

function inline(text: string, keyBase: string): ReactNode[] {
  const out: ReactNode[] = [];
  let last = 0;
  let n = 0;
  for (const match of text.matchAll(INLINE)) {
    const token = match[0];
    const at = match.index ?? 0;
    if (at > last) out.push(text.slice(last, at));
    const key = `${keyBase}-${n++}`;
    if (token.startsWith('**') || token.startsWith('__')) out.push(<strong key={key}>{token.slice(2, -2)}</strong>);
    else if (token.startsWith('`')) out.push(<code key={key} className={s.code}>{token.slice(1, -1)}</code>);
    else out.push(<em key={key}>{token.slice(1, -1)}</em>);
    last = at + token.length;
  }
  if (last < text.length) out.push(text.slice(last));
  return out;
}

type Block =
  | { kind: 'p'; lines: string[] }
  | { kind: 'h'; text: string }
  | { kind: 'ul' | 'ol'; items: string[] };

function parse(source: string): Block[] {
  const blocks: Block[] = [];
  let para: string[] | null = null;
  let list: { kind: 'ul' | 'ol'; items: string[] } | null = null;
  const flush = () => {
    if (para) blocks.push({ kind: 'p', lines: para });
    if (list) blocks.push(list);
    para = null;
    list = null;
  };
  for (const raw of source.replace(/\r\n?/g, '\n').split('\n')) {
    const line = raw.trimEnd();
    const bullet = /^\s*[-*•]\s+(.*)$/.exec(line);
    const ordered = /^\s*\d+[.)]\s+(.*)$/.exec(line);
    const heading = /^\s*#{1,6}\s+(.*)$/.exec(line);
    const current = list as { kind: 'ul' | 'ol'; items: string[] } | null;
    if (!line.trim()) {
      flush();
    } else if (heading) {
      flush();
      blocks.push({ kind: 'h', text: heading[1] });
    } else if (bullet || ordered) {
      const kind = bullet ? 'ul' : 'ol';
      const item = (bullet ?? ordered)![1];
      if (current && current.kind === kind) {
        current.items.push(item);
      } else {
        flush();
        list = { kind, items: [item] };
      }
    } else if (current && /^\s{2,}\S/.test(raw)) {
      // Indented continuation of the previous list item.
      current.items[current.items.length - 1] += ` ${line.trim()}`;
    } else {
      if (current) flush();
      if (!para) para = [];
      (para as string[]).push(line.trim());
    }
  }
  flush();
  return blocks;
}

export default function Markdown({ text }: { text: string }) {
  const blocks = parse(text);
  return (
    <div className={s.markdown}>
      {blocks.map((block, b) => {
        const key = `b${b}`;
        if (block.kind === 'h') return <p key={key} className={s.mdHeading}>{inline(block.text, key)}</p>;
        if (block.kind === 'p') {
          return (
            <p key={key}>
              {block.lines.map((line, i) => (
                <Fragment key={`${key}-${i}`}>
                  {i > 0 ? <br /> : null}
                  {inline(line, `${key}-${i}`)}
                </Fragment>
              ))}
            </p>
          );
        }
        const items = block.items.map((item, i) => <li key={`${key}-${i}`}>{inline(item, `${key}-${i}`)}</li>);
        return block.kind === 'ul' ? <ul key={key}>{items}</ul> : <ol key={key}>{items}</ol>;
      })}
    </div>
  );
}
