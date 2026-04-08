#!/usr/bin/env node
/**
 * Poss Mass Video Scraper
 *
 * Rips every video from all 10K+ Sora handles for training data.
 * Downloads the raw MP4 + captures prompt text as captions.
 *
 * Output structure:
 *   poss-data/
 *     videos/          — raw MP4 files named by post ID
 *     index.jsonl      — one JSON object per line: { id, prompt, video_path, creator, ... }
 *     progress.json    — resume state
 *
 * Usage:
 *   SORA_TOKEN="Bearer ..." node poss/scripts/mass-scrape.mjs
 *   SORA_TOKEN="..." node poss/scripts/mass-scrape.mjs --resume --concurrency=5
 */

import { writeFileSync, readFileSync, mkdirSync, existsSync, appendFileSync, statSync } from 'fs';
import { join, dirname } from 'path';
import { fileURLToPath } from 'url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT = join(__dirname, '..', '..');
const OUTPUT_DIR = join(ROOT, 'poss-data');
const VIDEOS_DIR = join(OUTPUT_DIR, 'videos');
const INDEX_FILE = join(OUTPUT_DIR, 'index.jsonl');
const PROGRESS_FILE = join(OUTPUT_DIR, 'progress.json');
const HANDLES_TXT = join(ROOT, 'sora-handles.txt');
const HANDLES_JSON = join(ROOT, 'sora-handles.json');

mkdirSync(VIDEOS_DIR, { recursive: true });

// ── Config ──
const SORA = 'https://sora.chatgpt.com';
const TOKEN = process.env.SORA_TOKEN;
if (!TOKEN) { console.error('Set SORA_TOKEN'); process.exit(1); }

const args = process.argv.slice(2);
const RESUME = args.includes('--resume');
const CONCURRENCY = parseInt((args.find(a => a.startsWith('--concurrency=')) || '').split('=')[1]) || 3;
const MAX_VIDEOS_PER_HANDLE = parseInt((args.find(a => a.startsWith('--max-per-handle=')) || '').split('=')[1]) || 50;
const SKIP_DOWNLOAD = args.includes('--metadata-only');

const sleep = ms => new Promise(r => setTimeout(r, ms));
const log = (...a) => console.log(`[${new Date().toISOString().slice(11, 19)}]`, ...a);

// ── Progress tracking ──
let progress = { completed: [], failed: [], totalVideos: 0, totalBytes: 0 };
if (RESUME && existsSync(PROGRESS_FILE)) {
  try { progress = JSON.parse(readFileSync(PROGRESS_FILE, 'utf8')); } catch {}
  log(`Resuming: ${progress.completed.length} handles done, ${progress.totalVideos} videos`);
}
const completedSet = new Set(progress.completed);
const failedSet = new Set(progress.failed);

function saveProgress() {
  progress.completed = [...completedSet];
  progress.failed = [...failedSet];
  writeFileSync(PROGRESS_FILE, JSON.stringify(progress, null, 2));
}

// ── Load handles ──
let handles = [];
if (existsSync(HANDLES_JSON)) {
  try {
    handles = JSON.parse(readFileSync(HANDLES_JSON, 'utf8'));
    log(`Loaded ${handles.length} handles from JSON (with user_ids)`);
  } catch {}
}
if (!handles.length && existsSync(HANDLES_TXT)) {
  const txt = readFileSync(HANDLES_TXT, 'utf8').trim().split('\n');
  handles = txt.map(line => ({ username: line.replace('@', '').trim(), user_id: null }));
  log(`Loaded ${handles.length} handles from TXT (need to resolve user_ids)`);
}

// ── API fetching ──
let requestCount = 0;
let rateLimitHits = 0;

async function soraFetch(path, retries = 3) {
  const url = path.startsWith('http') ? path : SORA + path;
  for (let i = 0; i <= retries; i++) {
    try {
      requestCount++;
      const res = await fetch(url, {
        headers: { 'Authorization': TOKEN, 'Accept': 'application/json' }
      });
      if (res.status === 401 || res.status === 403) throw new Error('AUTH_EXPIRED');
      if (res.status === 429) {
        rateLimitHits++;
        const wait = Math.min(30000, 2000 * Math.pow(2, i));
        log(`  Rate limited (${rateLimitHits}x), waiting ${wait / 1000}s...`);
        await sleep(wait);
        continue;
      }
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      return res.json();
    } catch (e) {
      if (e.message === 'AUTH_EXPIRED') throw e;
      if (i === retries) throw e;
      await sleep(1000 * (i + 1));
    }
  }
}

async function downloadVideo(url, filepath) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Download ${res.status}`);
  const buffer = Buffer.from(await res.arrayBuffer());
  writeFileSync(filepath, buffer);
  return buffer.length;
}

// ── Resolve user_id from username via feed search ──
const userIdCache = new Map();

async function resolveUserId(username) {
  if (userIdCache.has(username)) return userIdCache.get(username);

  // Try profile feed with username as path (some APIs support this)
  // Otherwise search the feed for this user
  try {
    const data = await soraFetch(`/backend/project_y/feed?limit=5&cut=nf2&q=${encodeURIComponent(username)}`);
    for (const item of (data?.items || [])) {
      const p = item?.creator_profile || item?.profile || {};
      if ((p?.username || '').toLowerCase() === username.toLowerCase()) {
        userIdCache.set(username, p.user_id || p.id);
        return p.user_id || p.id;
      }
    }
  } catch {}
  return null;
}

// ── Scrape one handle's complete video history ──
async function scrapeHandle(handle) {
  const username = handle.username;
  let userId = handle.user_id;

  if (!userId) {
    userId = await resolveUserId(username);
    if (!userId) {
      log(`  Could not resolve user_id for @${username}, skipping`);
      failedSet.add(username);
      return 0;
    }
  }

  let cursor = '';
  let videosDownloaded = 0;
  let pageNum = 0;

  while (videosDownloaded < MAX_VIDEOS_PER_HANDLE) {
    try {
      let path = `/backend/project_y/profile_feed/${encodeURIComponent(userId)}?limit=20&cut=nf2`;
      if (cursor) path += `&cursor=${encodeURIComponent(cursor)}`;

      const data = await soraFetch(path);
      const items = data?.items || [];
      if (!items.length) break;

      for (const item of items) {
        const post = item?.post || item;
        if (!post) continue;

        const att = post.attachments?.[0];
        if (!att) continue;

        const videoUrl = att.url || att.downloadable_url || att.encodings?.source?.path;
        if (!videoUrl) continue;

        const postId = String(post.id);
        const videoPath = join(VIDEOS_DIR, `${postId}.mp4`);
        const prompt = post.text || '';

        // Skip if already downloaded
        if (existsSync(videoPath)) {
          videosDownloaded++;
          continue;
        }

        // Download video
        let fileSize = 0;
        if (!SKIP_DOWNLOAD) {
          try {
            fileSize = await downloadVideo(videoUrl, videoPath);
            progress.totalBytes += fileSize;
          } catch (e) {
            log(`    Download failed ${postId}: ${e.message}`);
            continue;
          }
        }

        // Append to index
        const entry = {
          id: postId,
          prompt: prompt,
          video_path: `videos/${postId}.mp4`,
          creator: username,
          creator_id: userId,
          duration: att.duration_s || 0,
          width: att.width || 0,
          height: att.height || 0,
          views: post.view_count || 0,
          likes: post.like_count || 0,
          is_remix: !!(post.remix_of || post.remixed_from),
          remix_of: post.remix_of?.id || null,
          created_at: post.posted_at ? new Date(post.posted_at * 1000).toISOString() : null,
          file_size: fileSize,
        };

        appendFileSync(INDEX_FILE, JSON.stringify(entry) + '\n');
        videosDownloaded++;
        progress.totalVideos++;

        if (videosDownloaded % 5 === 0) {
          const mb = (progress.totalBytes / 1024 / 1024).toFixed(0);
          process.stdout.write(`\r  @${username}: ${videosDownloaded} videos (${mb}MB total)     `);
        }

        await sleep(200); // Be nice to the API
      }

      cursor = data?.next_cursor || data?.cursor || '';
      if (!cursor) break;
      pageNum++;
      await sleep(500);

    } catch (e) {
      if (e.message === 'AUTH_EXPIRED') throw e;
      log(`  Page error @${username}: ${e.message}`);
      break;
    }
  }

  return videosDownloaded;
}

// ── Batch processor with concurrency control ──
async function processBatch(batch) {
  const results = [];
  const queue = [...batch];
  const active = new Set();

  return new Promise((resolve, reject) => {
    function next() {
      while (active.size < CONCURRENCY && queue.length) {
        const handle = queue.shift();
        const username = handle.username;

        if (completedSet.has(username)) {
          next();
          return;
        }

        const promise = scrapeHandle(handle)
          .then(count => {
            completedSet.add(username);
            results.push({ username, count });
          })
          .catch(e => {
            if (e.message === 'AUTH_EXPIRED') {
              reject(e);
              return;
            }
            failedSet.add(username);
            results.push({ username, count: 0, error: e.message });
          })
          .finally(() => {
            active.delete(promise);
            if (queue.length === 0 && active.size === 0) {
              resolve(results);
            } else {
              next();
            }
          });

        active.add(promise);
      }
    }
    next();
  });
}

// ── Main ──
async function main() {
  log('════════════════════════════════════════════');
  log('  POSS Mass Video Scraper');
  log(`  Handles: ${handles.length}`);
  log(`  Concurrency: ${CONCURRENCY}`);
  log(`  Max videos/handle: ${MAX_VIDEOS_PER_HANDLE}`);
  log(`  Output: ${OUTPUT_DIR}`);
  log('════════════════════════════════════════════');

  // Filter already completed
  const remaining = handles.filter(h => !completedSet.has(h.username));
  log(`Remaining: ${remaining.length} handles (${completedSet.size} already done)`);

  // Process in batches of 100 for progress saving
  const BATCH_SIZE = 100;
  for (let i = 0; i < remaining.length; i += BATCH_SIZE) {
    const batch = remaining.slice(i, i + BATCH_SIZE);
    const batchNum = Math.floor(i / BATCH_SIZE) + 1;
    const totalBatches = Math.ceil(remaining.length / BATCH_SIZE);

    log(`\n─── Batch ${batchNum}/${totalBatches} (handles ${i + 1}-${i + batch.length}) ───`);

    try {
      const results = await processBatch(batch);
      const totalInBatch = results.reduce((s, r) => s + r.count, 0);
      log(`\n  Batch done: ${totalInBatch} videos from ${results.length} handles`);
    } catch (e) {
      if (e.message === 'AUTH_EXPIRED') {
        log('\n TOKEN EXPIRED — saving progress and exiting');
        log('  Refresh your SORA_TOKEN and run with --resume');
        saveProgress();
        process.exit(1);
      }
      log(`  Batch error: ${e.message}`);
    }

    saveProgress();

    const gb = (progress.totalBytes / 1024 / 1024 / 1024).toFixed(1);
    log(`  Progress: ${completedSet.size}/${handles.length} handles, ${progress.totalVideos} videos, ${gb}GB`);
    log(`  API requests: ${requestCount}, rate limits: ${rateLimitHits}`);
  }

  // Final summary
  log('\n════════════════════════════════════════════');
  log('  SCRAPING COMPLETE');
  log(`  Handles processed: ${completedSet.size}/${handles.length}`);
  log(`  Failed: ${failedSet.size}`);
  log(`  Total videos: ${progress.totalVideos}`);
  log(`  Total size: ${(progress.totalBytes / 1024 / 1024 / 1024).toFixed(1)}GB`);
  log(`  Index: ${INDEX_FILE}`);
  log('════════════════════════════════════════════');

  saveProgress();
}

main().catch(e => {
  log('FATAL:', e.message);
  saveProgress();
  process.exit(1);
});
