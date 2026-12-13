// Produces docs/screenshots/* (and a short GIF's frames) from the running compose stack (docker compose up -d).
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';

const here = path.dirname(fileURLToPath(import.meta.url));
const OUT = path.resolve(here, '../../docs/screenshots');
const FRAMES = path.join(OUT, 'frames');
const WEB = process.env.WEB_URL ?? 'http://localhost:3005';
const API = process.env.API_URL ?? 'http://localhost:8000';
fs.mkdirSync(FRAMES, { recursive: true });

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1600, height: 1000 } });
const shot = async (name, opts = {}) => {
  await page.screenshot({ path: path.join(OUT, name), ...opts });
  console.log('wrote', name);
};
let frame = 0;
const gifFrame = async () => page.screenshot({ path: path.join(FRAMES, `f${String(frame++).padStart(2, '0')}.png`) });

const ask = async (question) => {
  await page.fill('textarea[aria-label="question"]', question);
  await page.click('button.act:has-text("Ask")');
  await page.waitForSelector('.answer');
  await page.waitForFunction((q) => document.querySelector('textarea')?.value === q, question);
  await page.waitForLoadState('networkidle');
  await sleep(700);
};

await page.goto(WEB);
await page.waitForSelector('text=filings in', { state: 'detached' }).catch(() => undefined);
await page.waitForLoadState('networkidle');
await gifFrame();

// 1. Turkish question, cited answer, highlighted region on the rendered PDF page
await ask("Ledgerline'ın 2025 yılı hasılatı ne kadar oldu?");
await gifFrame();
await shot('01-ask-turkish-cited-answer.png');

// 2. English question answered from a table, citation opens the table on page 2
await ask("What was Harborlight's free cash flow in 2025?");
await gifFrame();
await shot('02-ask-table-answer.png');

// 3. unanswerable: the system abstains instead of guessing
await ask("What is the annual salary of Corvane's chief executive?");
await gifFrame();
await shot('03-ask-abstains.png');

// 4. Search lab: the same query through full-text, vector and hybrid
await page.click('button.tab:has-text("Search lab")');
await page.waitForSelector('.cols3 .hits li');
await sleep(500);
await gifFrame();
await shot('04-search-lab-three-retrievers.png');

// 5. Documents: layout-aware chunks drawn on the page, tables as their own chunks
await page.click('button.tab:has-text("Documents")');
await page.waitForSelector('.pagecanvas img');
await page.click('button.chip:has-text("page 2")');
await page.waitForLoadState('networkidle');
await sleep(900);
await gifFrame();
await shot('05-documents-chunk-layout.png');

// 6. Evaluation: recall@k / MRR per retriever, answer metrics, per-question ranks
await page.click('button.tab:has-text("Evaluation")');
await page.waitForSelector('.stats .stat');
await sleep(400);
await gifFrame();
await shot('06-evaluation.png');
await shot('07-evaluation-questions.png', { fullPage: true });

// 8. Swagger
await page.goto(`${API}/docs`);
await page.waitForSelector('.opblock');
await sleep(600);
await shot('08-openapi.png');

await browser.close();
