// verify.mjs — reproduce the practice-set result for this entry.
// Runs `node main.ts` on the kit's practice set, then prints per-instance
// bytes, scale/floor/target (from the kit manifest) and points, plus the
// total score and the wall time. Usage:
//   node verify.mjs [path-to-kit]
// The kit path defaults to the local competition kit.
import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, rmSync, statSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = fileURLToPath(new URL('.', import.meta.url));
const kit = process.argv[2] ?? '/home/hatch/workspace/makefun/png-squeeze-01-run-20261127-kit';
const inputDir = join(kit, 'practice/input');
const refDir = join(kit, 'practice/reference');
const outDir = join(here, '.verify-out');

if (!existsSync(join(inputDir, 'i001', 'image.png'))) {
  console.error('practice set not found under ' + kit);
  process.exit(1);
}
rmSync(outDir, { recursive: true, force: true });
mkdirSync(outDir, { recursive: true });

const t0 = Date.now();
execFileSync(process.execPath, [join(here, 'main.ts')], {
  env: { ...process.env, MAKEFUN_INPUT_DIR: inputDir, MAKEFUN_OUTPUT_DIR: outDir },
  stdio: 'inherit',
});
const wallMs = Date.now() - t0;

const manifest = JSON.parse(readFileSync(join(refDir, 'manifest.json'), 'utf8'));
let total = 0;
console.log('id     theme  bytes   scale    floor   target  points');
for (const inst of manifest.instances) {
  const bytes = statSync(join(outDir, inst.id, 'image.png')).size;
  const { scale_bytes: scale, floor_bytes: floor, target_bytes: target, theme } = inst.key;
  const points = Math.max(0, Math.min(1000, (1000 * (floor - bytes)) / (floor - target)));
  total += points;
  console.log(
    `${inst.id}  ${String(theme).padEnd(5)} ${String(bytes).padStart(7)} ${String(scale).padStart(7)} ${String(floor).padStart(7)} ${String(target).padStart(7)}  ${points.toFixed(3)}`,
  );
}
const score = Math.floor((total * 1000) / manifest.instances.length + 0.5);
console.log(`\ntotal score: ${score} (baseline fixed-paeth: 420399)`);
console.log(`wall time: ${(wallMs / 1000).toFixed(1)} s for ${manifest.instances.length} instances`);
rmSync(outDir, { recursive: true, force: true });
