// optimal.ts — my own DEFLATE encoder, written from the DEFLATE format (RFC 1951)
// as I understand it. It compresses one byte stream with optimal parsing:
// a shortest-path (dynamic programming) pass over the input chooses, at every
// position, between a literal and a match, priced by the Huffman code lengths
// that parse will actually use; the parse is then re-priced with the Huffman
// lengths it produced and run again, so the match choices and the codes agree.
// The stream is cut into fixed blocks, each with its own dynamic Huffman code
// (or a fixed-Huffman block when that is smaller). Nothing here is copied from
// any other implementation; the length/distance tables are the ones the format
// itself defines, and the Huffman builder is my own two-queue construction with
// the usual overflow repair for the 15-bit length limit.

const MAX_MATCH = 258;
const MIN_MATCH = 3;
const WINDOW = 32768;
const BLOCK = 131072;
const HASH_BITS = 16;
const HASH_SIZE = 1 << HASH_BITS;
const HASH_MASK = HASH_SIZE - 1;
const MAX_CAND = 64;

// Length symbols 257..285: base length and extra bits, in the format's own order.
const LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
// Distance symbols 0..29: base distance and extra bits.
const DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
// Per-length symbol and extra-bit value, indexed by length 0..258. The symbol
// runs to 285, past a byte's range, so this table is 16-bit (a Uint8Array
// would silently wrap 257 to 1 and emit literal codes for matches).
const LEN_SYM = new Uint16Array(259);
const LEN_SYM_EXTRA = new Uint8Array(259);
const LEN_SYM_BASE = new Uint16Array(259);
for (let s = 0; s < 29; s++) {
  const top = s === 28 ? 258 : LEN_BASE[s + 1] - 1;
  for (let l = LEN_BASE[s]; l <= top; l++) {
    LEN_SYM[l] = 257 + s;
    LEN_SYM_EXTRA[l] = LEN_EXTRA[s];
    LEN_SYM_BASE[l] = LEN_BASE[s];
  }
}
// Per-distance symbol and extra-bit value, indexed by distance 0..32768.
const DIST_SYM = new Uint8Array(WINDOW + 1);
const DIST_SYM_EXTRA = new Uint8Array(WINDOW + 1);
const DIST_SYM_BASE = new Uint16Array(WINDOW + 1);
for (let s = 0; s < 30; s++) {
  const top = s === 29 ? WINDOW : DIST_BASE[s + 1] - 1;
  for (let d = DIST_BASE[s]; d <= top; d++) {
    DIST_SYM[d] = s;
    DIST_SYM_EXTRA[d] = DIST_EXTRA[s];
    DIST_SYM_BASE[d] = DIST_BASE[s];
  }
}
// Fixed Huffman lengths, for the first pricing pass and for fixed blocks.
const FIXED_LIT_LEN = new Uint8Array(288);
for (let s = 0; s < 288; s++) FIXED_LIT_LEN[s] = s < 144 ? 8 : s < 256 ? 9 : s < 280 ? 7 : 8;

// ---------------------------------------------------------------------------
// Bit writer: DEFLATE packs bits least-significant-bit first inside each byte,
// and a Huffman code is emitted most-significant bit first.
class BitWriter {
  out: Uint8Array;
  pos: number;
  bitbuf: number;
  bitcnt: number;
  constructor(size: number) {
    this.out = new Uint8Array(size);
    this.pos = 0;
    this.bitbuf = 0;
    this.bitcnt = 0;
  }
  putBit(b: number): void {
    this.bitbuf |= (b & 1) << this.bitcnt;
    if (++this.bitcnt === 8) {
      this.out[this.pos++] = this.bitbuf;
      this.bitbuf = 0;
      this.bitcnt = 0;
    }
  }
  putBits(value: number, count: number): void {
    for (let i = 0; i < count; i++) this.putBit((value >>> i) & 1);
  }
  // Write a canonical Huffman code of `len` bits, most-significant bit first.
  putCode(code: number, len: number): void {
    for (let i = len - 1; i >= 0; i--) this.putBit((code >>> i) & 1);
  }
  alignByte(): void {
    if (this.bitcnt > 0) {
      this.out[this.pos++] = this.bitbuf;
      this.bitbuf = 0;
      this.bitcnt = 0;
    }
  }
  get length(): number {
    return this.pos + (this.bitcnt > 0 ? 1 : 0);
  }
}

// ---------------------------------------------------------------------------
// Huffman code lengths from symbol frequencies, capped at `maxLen` bits.
// Two-queue tree build (leaves arrive sorted, internal nodes are built in
// nondecreasing weight order, so both queues stay sorted), then the usual
// overflow repair: overlong codes are shortened two at a time and the freed
// capacity is spent one level shallower, and lengths are finally reassigned
// from the repaired per-length counts, shortest to the most frequent symbols.
function buildLengths(freq: ArrayLike<number>, maxLen: number): Uint8Array {
  const n = freq.length;
  const lengths = new Uint8Array(n);
  const used: number[] = [];
  for (let s = 0; s < n; s++) if (freq[s] > 0) used.push(s);
  const m = used.length;
  if (m === 0) return lengths;
  if (m === 1) {
    lengths[used[0]] = 1;
    return lengths;
  }
  used.sort((a, b) => freq[a] - freq[b] || a - b);
  const total = 2 * m - 1;
  const weight = new Float64Array(total);
  const parent = new Int32Array(total).fill(-1);
  for (let i = 0; i < m; i++) weight[i] = freq[used[i]];
  const queue: number[] = [];
  let leaf = 0;
  let head = 0;
  let next = m;
  const smallest = (): number => {
    const lv = leaf < m ? weight[leaf] : Infinity;
    const qv = head < queue.length ? weight[queue[head]] : Infinity;
    if (lv <= qv) return leaf++;
    return queue[head++];
  };
  for (let k = 0; k < m - 1; k++) {
    const a = smallest();
    const b = smallest();
    parent[a] = next;
    parent[b] = next;
    weight[next] = weight[a] + weight[b];
    queue.push(next);
    next++;
  }
  for (let i = 0; i < m; i++) {
    let d = 0;
    let node = i;
    while (parent[node] >= 0) {
      d++;
      node = parent[node];
    }
    lengths[used[i]] = d;
  }
  // Repair any length over the cap.
  let overflow = 0;
  const count = new Int32Array(maxLen + 1);
  for (let i = 0; i < m; i++) {
    const l = lengths[used[i]];
    if (l > maxLen) {
      overflow++;
      lengths[used[i]] = maxLen;
    }
    count[lengths[used[i]]]++;
  }
  while (overflow > 0) {
    let bits = maxLen - 1;
    while (bits > 0 && count[bits] === 0) bits--;
    count[bits]--;
    count[bits + 1] += 2;
    count[maxLen]--;
    overflow -= 2;
  }
  if (count.some((c) => c < 0)) throw new Error('bad Huffman length counts');
  // Reassign lengths from the repaired counts, shortest to most frequent.
  const byFreq = [...used].sort((a, b) => freq[b] - freq[a] || a - b);
  let at = 0;
  for (let l = 1; l <= maxLen; l++) {
    for (let k = 0; k < count[l]; k++) lengths[byFreq[at++]] = l;
  }
  return lengths;
}

// Canonical codes from lengths: codes are assigned in (length, symbol) order.
function canonicalCodes(lengths: Uint8Array): Uint16Array {
  const n = lengths.length;
  const codes = new Uint16Array(n);
  const order: number[] = [];
  for (let s = 0; s < n; s++) if (lengths[s] > 0) order.push(s);
  order.sort((a, b) => lengths[a] - lengths[b] || a - b);
  let code = 0;
  let prevLen = 0;
  for (const s of order) {
    code <<= lengths[s] - prevLen;
    codes[s] = code;
    code++;
    prevLen = lengths[s];
  }
  return codes;
}

// ---------------------------------------------------------------------------
// Optimal parse of one block. `litLen`/`distLen` price the transitions.
// Returns the token stream as two parallel arrays: kind (0 literal byte,
// otherwise match length) and value (byte, or distance).
interface Parse {
  tokKind: Int32Array; // 0 = literal, else match length
  tokVal: Int32Array; // literal byte, or match distance
  count: number;
  litFreq: Uint32Array;
  distFreq: Uint32Array;
}

function parseBlock(
  data: Uint8Array,
  bs: number,
  be: number,
  head: Int32Array,
  prev: Int32Array,
  litLen: Uint8Array,
  distLen: Uint8Array,
  maxCand: number = MAX_CAND,
): Parse {
  const n = be - bs;
  const cost = new Int32Array(n + 1);
  const arriveLen = new Int32Array(n + 1); // 0 = literal, else match length
  const arriveDist = new Int32Array(n + 1);
  const INF = 0x3fffffff;
  for (let i = 1; i <= n; i++) cost[i] = INF;
  // Price of a match of each length (literal/length symbol bits + extra bits).
  // A symbol the previous parse never used has length 0 in these tables, which
  // would price it as FREE and flood the parse with it; price unused symbols
  // at a plausible real cost instead (the final code will have to give them
  // a length if this parse uses them at all).
  const UNUSED_LIT = 12;
  const UNUSED_DIST = 8;
  const litCost = new Int32Array(256);
  for (let b = 0; b < 256; b++) litCost[b] = litLen[b] === 0 ? UNUSED_LIT : litLen[b];
  const lenCost = new Int32Array(MAX_MATCH + 1);
  for (let l = MIN_MATCH; l <= MAX_MATCH; l++) {
    const s = LEN_SYM[l];
    lenCost[l] = (litLen[s] === 0 ? UNUSED_LIT : litLen[s]) + LEN_SYM_EXTRA[l];
  }
  // Price of a match at each distance (distance symbol bits + extra bits).
  const distCost = new Int32Array(WINDOW + 1);
  for (let d = 1; d <= WINDOW; d++) {
    const s = DIST_SYM[d];
    distCost[d] = (distLen[s] === 0 ? UNUSED_DIST : distLen[s]) + DIST_SYM_EXTRA[d];
  }
  // Lengths worth trying for a match of length `top`: every short length, then
  // a log-spaced ladder — the cost of a longer match at the same distance is
  // almost always no worse, so the ladder loses almost nothing.
  const ladder = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 258];

  // Scratch space for this block's match candidates, reused at every
  // position so the search allocates nothing in the hot loop.
  const candLen = new Int32Array(MAX_CAND);
  const candDist = new Int32Array(MAX_CAND);

  for (let i = 0; i < n; i++) {
    const base = cost[i];
    const pos = bs + i;
    // Literal transition.
    const lc = base + litCost[data[pos]];
    if (lc < cost[i + 1]) {
      cost[i + 1] = lc;
      arriveLen[i + 1] = 0;
      arriveDist[i + 1] = data[pos];
    }
    // Match search, only when three bytes remain in the block.
    if (be - pos >= MIN_MATCH) {
      const h = ((((data[pos] << 8) | data[pos + 1]) << 8 | data[pos + 2]) * 2654435761) >>> (32 - HASH_BITS);
      let p = head[h];
      let bestLen = 0;
      let bestDist = 0;
      let candCount = 0;
      let tried = 0;
      const maxLen = Math.min(MAX_MATCH, be - pos);
      while (p >= 0 && tried < maxCand) {
        const dist = pos - p;
        if (dist > WINDOW) break;
        // A candidate that cannot beat the best length at a nearer distance
        // is dominated: its match is no longer and no closer, so skip the
        // full compare (its length is at most bestLen, seen at bestLen).
        if (bestLen >= MIN_MATCH && dist >= bestDist && data[p + bestLen] !== data[pos + bestLen]) {
          p = prev[p];
          tried++;
          continue;
        }
        let len = 0;
        while (len < maxLen && data[p + len] === data[pos + len]) len++;
        if (len >= MIN_MATCH) {
          if (len > bestLen || (len === bestLen && dist < bestDist)) {
            bestLen = len;
            bestDist = dist;
          }
          // Keep one candidate per length, the nearest at that length.
          let dup = -1;
          for (let k = 0; k < candCount; k++) {
            if (candLen[k] === len) {
              dup = k;
              break;
            }
          }
          if (dup >= 0) {
            if (dist < candDist[dup]) candDist[dup] = dist;
          } else if (candCount < maxCand) {
            candLen[candCount] = len;
            candDist[candCount] = dist;
            candCount++;
          }
        }
        if (len >= 64 && tried >= 3) break;
        if (bestLen >= maxLen) break;
        p = prev[p];
        tried++;
      }
      // Register this position in the hash chains for later positions.
      prev[pos] = head[h];
      head[h] = pos;
      // Offer every candidate at its own full length, and the longest
      // overall at ladder lengths as well: the dynamic program then picks
      // the combination that prices best, not just the longest match.
      for (let k = 0; k < candCount; k++) {
        const top = candLen[k];
        const nc = base + lenCost[top] + distCost[candDist[k]];
        if (nc < cost[i + top]) {
          cost[i + top] = nc;
          arriveLen[i + top] = top;
          arriveDist[i + top] = candDist[k];
        }
      }
      if (bestLen >= MIN_MATCH) {
        const dc = distCost[bestDist];
        for (const l of ladder) {
          if (l > bestLen) break;
          const nc = base + lenCost[l] + dc;
          if (nc < cost[i + l]) {
            cost[i + l] = nc;
            arriveLen[i + l] = l;
            arriveDist[i + l] = bestDist;
          }
        }
      }
    } else {
      // Too close to the block end for a match: still register the position.
      if (be - pos >= 1 && pos + 2 < data.length) {
        const h = ((((data[pos] << 8) | data[pos + 1]) << 8 | data[pos + 2]) * 2654435761) >>> (32 - HASH_BITS);
        prev[pos] = head[h];
        head[h] = pos;
      }
    }
  }

  // Walk back from the block end to recover the token stream.
  const tokKind = new Int32Array(n);
  const tokVal = new Int32Array(n);
  const litFreq = new Uint32Array(286);
  const distFreq = new Uint32Array(30);
  let count = 0;
  let i = n;
  while (i > 0) {
    const l = arriveLen[i];
    if (l === 0) {
      const b = arriveDist[i];
      tokKind[count] = 0;
      tokVal[count] = b;
      litFreq[b]++;
      count++;
      i--;
    } else {
      const d = arriveDist[i];
      tokKind[count] = l;
      tokVal[count] = d;
      litFreq[LEN_SYM[l]]++;
      distFreq[DIST_SYM[d]]++;
      count++;
      i -= l;
    }
  }
  // Reverse into forward order.
  for (let a = 0, b = count - 1; a < b; a++, b--) {
    let t = tokKind[a];
    tokKind[a] = tokKind[b];
    tokKind[b] = t;
    t = tokVal[a];
    tokVal[a] = tokVal[b];
    tokVal[b] = t;
  }
  litFreq[256]++; // end of block
  return { tokKind, tokVal, count, litFreq, distFreq };
}

// ---------------------------------------------------------------------------
// Encode the literal/length + distance code lengths of a dynamic block with
// run-length codes 16/17/18, and build the code-length Huffman code.
const CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

interface DynHeader {
  litLen: Uint8Array;
  distLen: Uint8Array;
  clLen: Uint8Array;
  clCode: Uint16Array;
  seqSym: number[];
  seqExtra: number[];
  hlit: number;
  hdist: number;
  hclen: number;
  headerBits: number;
}

// The run-length encoder, written as its own function so the index advance is
// plain to read.
function dynamicHeaderRle(litLen: Uint8Array, distLen: Uint8Array, hlit: number, hdist: number): DynHeader {
  const all = new Uint8Array(hlit + hdist);
  all.set(litLen.subarray(0, hlit), 0);
  all.set(distLen.subarray(0, hdist), hlit);
  const seqSym: number[] = [];
  const seqExtra: number[] = [];
  const clFreq = new Uint32Array(19);
  const push = (sym: number, extra: number): void => {
    seqSym.push(sym);
    seqExtra.push(extra);
    clFreq[sym]++;
  };
  let i = 0;
  while (i < all.length) {
    const v = all[i];
    let run = 1;
    while (i + run < all.length && all[i + run] === v) run++;
    const start = i;
    if (v === 0) {
      let r = run;
      while (r >= 11) {
        const chunk = Math.min(r, 138);
        push(18, chunk - 11);
        r -= chunk;
      }
      if (r >= 3) {
        push(17, r - 3);
        r = 0;
      }
      while (r-- > 0) push(0, 0);
    } else {
      push(v, 0);
      let r = run - 1;
      while (r >= 3) {
        const chunk = Math.min(r, 6);
        push(16, chunk - 3);
        r -= chunk;
      }
      while (r-- > 0) push(v, 0);
    }
    i = start + run;
  }
  const clLen = buildLengths(clFreq, 7);
  const clCode = canonicalCodes(clLen);
  let hclen = 19;
  while (hclen > 4 && clLen[CL_ORDER[hclen - 1]] === 0) hclen--;
  let headerBits = 3 + 5 + 5 + 4 + hclen * 3;
  for (let k = 0; k < seqSym.length; k++) {
    headerBits += clLen[seqSym[k]];
    if (seqSym[k] === 16) headerBits += 2;
    else if (seqSym[k] === 17) headerBits += 3;
    else if (seqSym[k] === 18) headerBits += 7;
  }
  return { litLen, distLen, clLen, clCode, seqSym, seqExtra, hlit, hdist, hclen, headerBits };
}

function dynamicHeaderFull(litFreq: Uint32Array, distFreq: Uint32Array): DynHeader {
  let litLen = buildLengths(litFreq, 15);
  let distLen = buildLengths(distFreq, 15);
  const fixSingle = (lens: Uint8Array, hi: number): Uint8Array => {
    let used = 0;
    let first = -1;
    for (let s = 0; s < hi; s++) if (lens[s] > 0) {
      used++;
      if (first < 0) first = s;
    }
    if (used < 2) {
      const out = Uint8Array.from(lens);
      for (let s = 0; s < hi; s++) {
        if (s !== first && out[s] === 0) {
          out[s] = 1;
          break;
        }
      }
      return out;
    }
    return lens;
  };
  litLen = fixSingle(litLen, 286);
  distLen = fixSingle(distLen, 30);
  let hlit = 286;
  while (hlit > 257 && litLen[hlit - 1] === 0) hlit--;
  let hdist = 30;
  while (hdist > 1 && distLen[hdist - 1] === 0) hdist--;
  const hdr = dynamicHeaderRle(litLen, distLen, hlit, hdist);
  hdr.litLen = litLen;
  hdr.distLen = distLen;
  return hdr;
}

// Emit one block's tokens with a dynamic header, or a fixed-Huffman block,
// whichever is smaller in bits; if both would be larger than the raw bytes,
// store the block uncompressed instead (so no input can ever make the
// encoder grow the stream past its own buffer). Returns the bit count written.
function emitBlock(
  bw: BitWriter,
  parse: Parse,
  isFinal: boolean,
  data: Uint8Array,
  bs: number,
  be: number,
): number {
  const startBits = bw.pos * 8 + bw.bitcnt;
  const hdr = dynamicHeaderFull(parse.litFreq, parse.distFreq);
  const litCode = canonicalCodes(hdr.litLen);
  const distCode = canonicalCodes(hdr.distLen);
  // Bit cost of the tokens under the dynamic code.
  let dynBits = hdr.headerBits;
  let fixBits = 3;
  const fixLitCode = canonicalCodes(FIXED_LIT_LEN);
  for (let t = 0; t < parse.count; t++) {
    if (parse.tokKind[t] === 0) {
      const b = parse.tokVal[t];
      dynBits += hdr.litLen[b];
      fixBits += FIXED_LIT_LEN[b];
    } else {
      const l = parse.tokKind[t];
      const d = parse.tokVal[t];
      dynBits += hdr.litLen[LEN_SYM[l]] + LEN_SYM_EXTRA[l] + hdr.distLen[DIST_SYM[d]] + DIST_SYM_EXTRA[d];
      fixBits += FIXED_LIT_LEN[LEN_SYM[l]] + LEN_SYM_EXTRA[l] + 5 + DIST_SYM_EXTRA[d];
    }
  }
  dynBits += hdr.litLen[256];
  fixBits += FIXED_LIT_LEN[256];
  const rawBits = (be - bs) * 8;
  if (Math.min(dynBits, fixBits) > rawBits + 40) {
    // Store the block raw, in stored sub-blocks of at most 65,535 bytes.
    let at = bs;
    while (true) {
      const chunk = Math.min(65535, be - at);
      const last = at + chunk >= be;
      bw.putBit(isFinal && last ? 1 : 0);
      bw.putBits(0, 2); // BTYPE 00, stored
      bw.alignByte();
      bw.out[bw.pos++] = chunk & 0xff;
      bw.out[bw.pos++] = (chunk >>> 8) & 0xff;
      bw.out[bw.pos++] = (~chunk) & 0xff;
      bw.out[bw.pos++] = ((~chunk) >>> 8) & 0xff;
      bw.out.set(data.subarray(at, at + chunk), bw.pos);
      bw.pos += chunk;
      at += chunk;
      if (last) break;
    }
    return bw.pos * 8 + bw.bitcnt - startBits;
  }
  if (fixBits <= dynBits) {
    bw.putBit(isFinal ? 1 : 0);
    bw.putBits(1, 2); // BTYPE 01, fixed Huffman
    for (let t = 0; t < parse.count; t++) {
      if (parse.tokKind[t] === 0) {
        const b = parse.tokVal[t];
        bw.putCode(fixLitCode[b], FIXED_LIT_LEN[b]);
      } else {
        const l = parse.tokKind[t];
        const d = parse.tokVal[t];
        const ls = LEN_SYM[l];
        bw.putCode(fixLitCode[ls], FIXED_LIT_LEN[ls]);
        bw.putBits(l - LEN_SYM_BASE[l], LEN_SYM_EXTRA[l]);
        const ds = DIST_SYM[d];
        bw.putCode(ds, 5); // fixed distance codes are the 5-bit symbol itself, most-significant bit first
        bw.putBits(d - DIST_SYM_BASE[d], DIST_SYM_EXTRA[d]);
      }
    }
    bw.putCode(fixLitCode[256], FIXED_LIT_LEN[256]);
  } else {
    bw.putBit(isFinal ? 1 : 0);
    bw.putBits(2, 2); // BTYPE 10, dynamic Huffman
    bw.putBits(hdr.hlit - 257, 5);
    bw.putBits(hdr.hdist - 1, 5);
    bw.putBits(hdr.hclen - 4, 4);
    for (let k = 0; k < hdr.hclen; k++) bw.putBits(hdr.clLen[CL_ORDER[k]], 3);
    for (let k = 0; k < hdr.seqSym.length; k++) {
      const s = hdr.seqSym[k];
      bw.putCode(hdr.clCode[s], hdr.clLen[s]);
      if (s === 16) bw.putBits(hdr.seqExtra[k], 2);
      else if (s === 17) bw.putBits(hdr.seqExtra[k], 3);
      else if (s === 18) bw.putBits(hdr.seqExtra[k], 7);
    }
    for (let t = 0; t < parse.count; t++) {
      if (parse.tokKind[t] === 0) {
        const b = parse.tokVal[t];
        bw.putCode(litCode[b], hdr.litLen[b]);
      } else {
        const l = parse.tokKind[t];
        const d = parse.tokVal[t];
        const ls = LEN_SYM[l];
        bw.putCode(litCode[ls], hdr.litLen[ls]);
        bw.putBits(l - LEN_SYM_BASE[l], LEN_SYM_EXTRA[l]);
        const ds = DIST_SYM[d];
        bw.putCode(distCode[ds], hdr.distLen[ds]);
        bw.putBits(d - DIST_SYM_BASE[d], DIST_SYM_EXTRA[d]);
      }
    }
    bw.putCode(litCode[256], hdr.litLen[256]);
  }
  return bw.pos * 8 + bw.bitcnt - startBits;
}

// Adler-32, in the usual chunked form.
export function adler32(data: Uint8Array): number {
  let a = 1;
  let b = 0;
  let i = 0;
  while (i < data.length) {
    const end = Math.min(data.length, i + 5552);
    for (; i < end; i++) {
      a += data[i];
      b += a;
    }
    a %= 65521;
    b %= 65521;
  }
  return ((b << 16) | a) >>> 0;
}

/**
 * Compress `data` with optimal parsing and return a whole zlib stream
 * (2-byte header, the DEFLATE blocks, Adler-32). `passes` counts the
 * shortest-path runs: the first is priced by fixed Huffman lengths, each
 * later one by the lengths the previous parse produced. `refineCand` caps
 * the chain walk of the refinement passes (the first pass always uses the
 * full walk): a refinement pass mostly re-prices matches the first pass
 * already found, so a short walk there buys nearly the same improvement
 * for much less work.
 */
export function deflateOptimal(data: Uint8Array, passes = 2, refineCand = MAX_CAND): Uint8Array {
  const n = data.length;
  const head = new Int32Array(HASH_SIZE).fill(-1);
  const prev = new Int32Array(n).fill(-1);
  // Generous bit budget: twice the raw size plus slack, so even an
  // incompressible block (fixed Huffman, ~9 bits a byte) fits with room.
  const bw = new BitWriter(2 * n + 65536 + Math.ceil(n / BLOCK) * 4096);
  const blocks: { bs: number; be: number }[] = [];
  for (let bs = 0; bs < n; bs += BLOCK) blocks.push({ bs, be: Math.min(n, bs + BLOCK) });
  if (n === 0) blocks.push({ bs: 0, be: 0 });
  for (let bi = 0; bi < blocks.length; bi++) {
    const { bs, be } = blocks[bi];
    const isFinal = bi === blocks.length - 1;
    // Reset the hash chains at each block start: matches may still reach
    // into earlier blocks through `prev`, but the heads start fresh so the
    // parse of one block never depends on how far an earlier block's walk
    // went — the work per block stays bounded and deterministic.
    head.fill(-1);
    let litLen: Uint8Array = FIXED_LIT_LEN;
    let distLen = new Uint8Array(30).fill(5);
    let parse: Parse | null = null;
    for (let p = 0; p < passes; p++) {
      // Rebuild the chains for this block from the data before it, so a
      // re-parse sees exactly the same match candidates as the first.
      head.fill(-1);
      for (let j = Math.max(0, bs - WINDOW); j < bs; j++) {
        if (j + 2 >= bs) break;
        const h = ((((data[j] << 8) | data[j + 1]) << 8 | data[j + 2]) * 2654435761) >>> (32 - HASH_BITS);
        prev[j] = head[h];
        head[h] = j;
      }
      parse = parseBlock(data, bs, be, head, prev, litLen, distLen, p === 0 ? MAX_CAND : refineCand);
      if (p + 1 < passes) {
        litLen = buildLengths(parse.litFreq, 15);
        distLen = buildLengths(parse.distFreq, 15);
      }
    }
    emitBlock(bw, parse as Parse, isFinal, data, bs, be);
  }
  bw.alignByte();
  const bodyLen = bw.pos;
  const out = new Uint8Array(bodyLen + 6);
  out.set(bw.out.subarray(0, bodyLen), 2);
  out[0] = 0x78;
  out[1] = 0x9c;
  const ad = adler32(data);
  out[bodyLen + 2] = (ad >>> 24) & 0xff;
  out[bodyLen + 3] = (ad >>> 16) & 0xff;
  out[bodyLen + 4] = (ad >>> 8) & 0xff;
  out[bodyLen + 5] = ad & 0xff;
  return out;
}
