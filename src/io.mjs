import { writeFileSync } from "node:fs";

// Binary PGM (P5) writer, handy for inspecting reconstructions without any
// image library dependency.
export function writePGM(path, img, N, maxval = 255) {
  const header = `P5\n${N} ${N}\n${maxval}\n`;
  const data = Buffer.alloc(N * N);
  for (let i = 0; i < N * N; i++) {
    data[i] = Math.max(0, Math.min(255, Math.round(img[i] * maxval)));
  }
  writeFileSync(path, Buffer.concat([Buffer.from(header, "ascii"), data]));
}
