// Typesets the equations in every post ahead of time, so they're part of the page when it loads.
// Run `npm run equations` in this folder after adding or changing equations, with the site
// running on localhost:4000 and finished rebuilding, then commit the changes in _data/equations.
// Until then, new equations still work: the browser typesets them, a moment after the page appears.

import { mkdir, rm, writeFile } from 'node:fs/promises';
import MathJax from 'mathjax';

const site = process.env.SITE ?? 'http://localhost:4000';
const root = new URL('..', import.meta.url);

await MathJax.init({
  loader: { load: ['input/tex', 'output/svg', 'a11y/assistive-mml'] },
  svg: { fontCache: 'none' },
  output: { font: 'mathjax-newcm' }
});
const adaptor = MathJax.startup.adaptor;

const decode = html => html.replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"').replace(/&#36;/g, '$').replace(/&#39;/g, "'").replace(/&amp;/g, '&');
// Dollars and backslashes are hidden, so that filling in one equation can't find its source inside another
const encode = source => source.replace(/"/g, '&quot;').replace(/\$/g, '&#36;').replace(/\\/g, '&#92;');

const delimited = /\$\$([^]+?)\$\$|\\\[([^]+?)\\\]|\\\(([^]+?)\\\)|(?<!\\)\$([^$<]+)\$/;
const typeset = async (source, glyphs) => {
  const [, ...groups] = source.match(delimited);
  const display = groups[0] !== undefined || groups[1] !== undefined;
  const node = await MathJax.tex2svgPromise(decode(groups.find(group => group !== undefined)), { display });
  const html = adaptor.outerHTML(node)
    .replace(/ data-(latex|mjx-texclass|c)="[^"]*"/g, '')
    .replace(/<path d="([^"]+)"><\/path>/g, (_, outline) => {
      if (!glyphs.has(outline)) glyphs.set(outline, `glyph-${glyphs.size}`);
      return `<use href="#${glyphs.get(outline)}"/>`;
    });
  if (html.includes('data-mjx-error')) console.warn(`  Error in ${source}`);
  return `<span class="equation" data-source="${encode(source)}">${html}</span>`;
};

const get = async path => {
  const response = await fetch(site + path);
  const page = await response.text();
  if (!response.ok || !page.includes('</html>')) throw new Error(`${path} didn't load properly (status ${response.status}). Is the site still building?`);
  return page;
};
const home = await get('/');
const posts = [...home.matchAll(/<h2><a href="([^"]+)"/g)].map(match => match[1]);
await mkdir(new URL('_data/equations/', root), { recursive: true });

for (const post of posts) {
  const page = await get(post);
  const [start, end] = [page.indexOf('<div class="entry">'), page.indexOf('<div class="date">')];
  if (start < 0 || end < start) throw new Error(`Can't find the article in ${post}. Has _layouts/post.html changed?`);
  const article = page.slice(start, end)
    // Back to the source of equations that are already typeset
    .replace(/<span class="equation" data-source="([^"]*)">[^]*?<\/mjx-container><\/span>/g, (_, source) => source.replace(/&quot;/g, '"').replace(/&#36;/g, '$').replace(/&#92;/g, '\\'));
  const code = /<(pre|code|script|style)\b[^]*?<\/\1>/g;
  const samples = (article.match(code) ?? []).join('\n');
  // The first copy of an equation's source gets filled in. If a code sample has one too, that could be
  // the wrong copy, so the browser typesets those instead
  const sources = [...article.replace(code, '').matchAll(new RegExp(delimited, 'g'))]
    .map(match => match[0]).filter(source => !samples.includes(source));
  const unique = [...new Set(sources)];
  const equations = [];
  const glyphs = new Map(); // letter shapes, drawn once per page and reused
  for (const source of unique) equations.push({ source, html: await typeset(source, glyphs) });
  const name = post.replaceAll('/', '');
  const file = new URL(`_data/equations/${name}.json`, root);
  if (sources.length) {
    await writeFile(file, JSON.stringify({
      order: sources.map(source => unique.indexOf(source)),
      glyphs: [...glyphs].map(([outline, id]) => `<path id="${id}" d="${outline}"/>`).join(''),
      equations
    }, null, 1) + '\n');
  } else {
    await rm(file, { force: true });
  }
  console.log(`${name}: ${sources.length} equations`);
}

const css = adaptor.textContent(MathJax.svgStylesheet());
await writeFile(new URL('_sass/_equations.scss', root), `// Made by _typeset/typeset.mjs\n\n${css}\n`);
process.exit();
