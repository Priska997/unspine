// Run from the repo checkout with Node 22+, Playwright (Chromium), ffmpeg, and the
// project's .venv. Set CHROME for another Chromium binary. No server or downloads.
// Example isolated setup if Playwright isn't already installed (use Georgia and Menlo):
//   deps=$(mktemp -d) && npm install --prefix "$deps" playwright@1.62.1
//   "$deps/node_modules/.bin/playwright" install chromium
//   export NODE_PATH="$deps/node_modules"
//   node scripts/trailer/render.mjs
//   node scripts/trailer/render.mjs --stills /tmp/proof 1.2 4.2 6.2 7.6 9.8 13 16
import { createRequire } from 'node:module';
import { execFileSync, spawn } from 'node:child_process';
import { once } from 'node:events';
import { mkdtempSync, readFileSync, renameSync, rmSync, writeFileSync, statSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { score } from './score.mjs';

const { chromium } = createRequire(import.meta.url)('playwright');
process.chdir(fileURLToPath(new URL('../../', import.meta.url)));
const [mode, proofDir, ...seconds] = process.argv.slice(2);
const fps = 30, duration = 17.2;
const tmp = mkdtempSync(join(tmpdir(), 'unspine-trailer-'));
const run = (...args) => execFileSync('ffmpeg', ['-loglevel','error','-y', ...args]);
const read = name => readFileSync('demo/output/' + name, 'utf8');

async function prepare(browser) {
  const report = JSON.parse(execFileSync('.venv/bin/python', ['-B','scripts/verify_demo.py']));
  const manifest = JSON.parse(read('manifest.json'));
  const {pages, source} = manifest;
  const hero = pages[3], thumb = pages[1];
  if (!thumb.metrics.thumb_removed || hero.geometry.engine !== 'mesh' || hero.ocr.engine !== 'vision')
    throw Error('Expected the frozen mesh / Vision demo with a cleaned margin.');
  const words = hero.ocr.lines.flatMap(l => l.words);
  const i = words.findIndex((w,n) => w.text === 'visible' && words[n+1]?.text === 'spectrum');
  if (i < 0) throw Error('Could not locate the search result.');
  const stills = pages.filter(p => p.side === 'left');
  const files = new Map(stills.map((p,n) => ['spread'+n,'demo/output/'+p.paths.frame]));
  for (const p of [thumb,hero]) {
    for (const tile of ['before','after','mesh'])
      files.set(p.id + tile, 'demo/output/compare/'+p.id+'/'+tile+'.png');
  }
  // The first leaf turns from 4.0 to 5.5 s in the synthetic source. Compress to 0.8 s.
  run('-ss','4','-t','1.5','-i','demo/input/book.mp4','-vf','fps=16,scale=1344:756:flags=lanczos',
      '-frames:v','24','-start_number','0',join(tmp,'turn%d.png'));
  for (let j=0;j<24;j++) files.set('turn'+j, join(tmp,'turn'+j+'.png'));
  const page = await browser.newPage({viewport:{width:1920,height:1080}});
  // Resolve only the listed local assets. No requests leave the browser.
  await page.route('**/*', route => {
    const name = new URL(route.request().url()).pathname.slice(1);
    if (!name) return route.fulfill({contentType:'text/html',body:'<!doctype html><canvas width="1920" height="1080"></canvas>'});
    return files.has(name) ? route.fulfill({path:files.get(name),contentType:'image/png'}) : route.abort();
  });
  await page.goto('http://unspine.invalid/');
  await page.addScriptTag({path:'scripts/trailer/film.js'});
  await page.evaluate(data => window.loadFilm(data), {
    fps, assets:[...files.keys()], source, times:stills.map(p=>p.timestamp_ms),
    count:pages.length, hero, box:[...words[i].box.slice(0,2),...words[i+1].box.slice(2)],
    shadow:report.summary.median_paper_L_std_reduction,
    words:pages.reduce((sum,p)=>sum+p.metrics.ocr_word_count,0), markdown:read('book.md')
  });
  return async n => Buffer.from(await page.evaluate(frame => {
    window.__seek(frame);
    return document.querySelector('canvas').toDataURL().split(',')[1];
  }, n),'base64');
}

async function movie(frame) {
  const audio = join(tmp,'score.f32');
  writeFileSync(audio, score(duration));
  const encoder = spawn('ffmpeg', ['-loglevel','error','-y','-f','image2pipe','-framerate',String(fps),
    '-c:v','png','-i','pipe:0','-f','f32le','-ar','48000','-ac','2','-i',audio,
    '-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p',
    '-color_primaries','bt709','-color_trc','bt709','-colorspace','bt709',
    '-c:v','libx264','-crf','18','-preset','medium','-movflags','+faststart',
    '-c:a','aac','-b:a','192k',join(tmp,'launch.mp4')], {stdio:['pipe','ignore','inherit']});
  const done = once(encoder,'close');
  try {
    for (let n=0;n<duration*fps;n++) {
      if (n%60===0) console.log(n/fps+' s');
      if (!encoder.stdin.write(await frame(n))) await once(encoder.stdin,'drain');
    }
  } finally { encoder.stdin.end(); }
  if ((await done)[0] !== 0) throw Error('Video encoding failed');
  renameSync(join(tmp,'launch.mp4'),'demo/launch.mp4');
}

function gif() {
  const scale = 'fps=15,scale=960:-2:flags=lanczos';
  const palette = join(tmp,'palette.png'), out = join(tmp,'launch.gif');
  run('-i','demo/launch.mp4','-vf',scale+',palettegen=stats_mode=full','-frames:v','1',palette);
  run('-i','demo/launch.mp4','-i',palette,'-filter_complex',
    '[0:v]'+scale+'[v];[v][1:v]paletteuse=dither=sierra2_4a:diff_mode=rectangle',
    '-loop','0',out);
  console.log('GIF bytes', statSync(out).size);
  renameSync(out,'demo/launch.gif');
}

try {
  if (mode !== '--gif') {
    const browser = await chromium.launch({executablePath:process.env.CHROME,
      args:['--disable-accelerated-2d-canvas','--force-color-profile=srgb']});
    try {
      const frame = await prepare(browser);
      if (mode === '--stills') {
        for (const s of seconds) writeFileSync(join(proofDir,s+'.png'),await frame(Math.round(s*fps)));
      } else await movie(frame);
    } finally { await browser.close(); }
  }
  if (mode !== '--stills') gif();
} finally { rmSync(tmp,{recursive:true,force:true}); }
