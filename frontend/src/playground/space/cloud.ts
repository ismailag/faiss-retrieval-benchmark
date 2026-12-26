import { aurora } from "../../theme";

/**
 * The placeholder of a map that is not there yet: a grid of dots with slow waves in it. Where a wave
 * is, the dots grow, drift a little and take the colors of the map. Everything is a function of the
 * time, so a skeleton that replaces another one goes on where that one was.
 */

const smooth = (from: number, to: number, value: number): number => {
  const t = Math.min(1, Math.max(0, (value - from) / (to - from)));
  return t * t * (3 - 2 * t);
};

/** How fast the waves are. */
const SPEED = 1.6;

/** How far a place is bent away: waves over bent places look like a liquid and not like stripes. */
const bendX = (y: number, s: number) => 0.9 * Math.sin(0.9 * y + 0.5 * s) + 0.45 * Math.sin(1.9 * y - 0.37 * s + 1.3);
const bendY = (x: number, s: number) => 0.9 * Math.sin(0.8 * x - 0.43 * s + 2) + 0.4 * Math.sin(2.1 * x + 0.31 * s);

/** The height of the waves at a place that is bent already, from -3 to 3. */
const waves = (a: number, b: number, s: number) =>
  Math.sin(1.3 * a + 0.6 * s) + Math.sin(1.5 * b - 0.5 * s + 4) + Math.sin(0.9 * (a - b) + 0.4 * s + 1);

export interface Dot {
  x: number;
  y: number;
  radius: number;
  /** Its light, from 0 at rest to 1 on top of a wave. */
  level: number;
}

/** The dots of a view of this size at a time in seconds. */
export function dotsAt(width: number, height: number, seconds: number): Dot[] {
  const time = seconds * SPEED;
  // A little wider apart in a wide view, and waves as large as the view asks for: the same picture in
  // every window, for about the same work.
  const gap = Math.min(21, Math.max(14, width / 110));
  const wave = Math.max(70, Math.min(width, height) * 0.24);
  const columns = Math.floor(width / gap);
  const rows = Math.floor(height / gap);
  // A row bends all its dots to the side by the same length, and a column up or down.
  const columnX = Array.from({ length: columns }, (_, column) => width / 2 + (column - (columns - 1) / 2) * gap);
  const columnBend = columnX.map((x) => bendY(x / wave, time));
  const places: { x: number; y: number; dx: number; dy: number; inside: number; top: number }[] = [];
  let [weight, sum, squares] = [0, 0, 0];
  for (let row = 0; row < rows; row++) {
    const y = height / 2 + (row - (rows - 1) / 2) * gap;
    const dx = bendX(y / wave, time);
    for (const [column, x] of columnX.entries()) {
      // The cloud ends before the edges of the view, like the map.
      const inside = 1 - smooth(0.4, 1, Math.hypot((x / width - 0.5) / 0.47, (y / height - 0.5) / 0.47));
      if (inside < 0.04) continue;
      const dy = columnBend[column] ?? 0;
      const top = waves(x / wave + dx, y / wave + dy, time);
      places.push({ x, y, dx, dy, inside, top });
      weight += inside;
      sum += inside * top;
      squares += inside * top * top;
    }
  }
  // As a camera does: the light is measured against the whole picture. So it moves from place to place,
  // but the picture as a whole never gets darker or brighter, which would look like a flash.
  const mean = sum / weight;
  const spread = Math.sqrt(squares / weight - mean * mean);
  return places.map(({ x, y, dx, dy, inside, top }) => {
    const level = inside * smooth(mean - 0.45 * spread, mean + 1.75 * spread, top);
    return {
      x: x + dx * level * 0.22 * gap,
      y: y + dy * level * 0.22 * gap,
      radius: gap * (0.05 * Math.sqrt(inside) + 0.068 * level),
      level,
    };
  });
}

const LEVELS = 32;
/** The brightest dot stops at mint: the end of the scale is almost white, which looks hard here. */
const BRIGHTEST = 0.84;
const REST = { color: [150, 150, 150], alpha: 0.3 };

/** The color of each level of light: gray at rest, then through the scale of the map. */
export const levelColors: readonly string[] = Array.from({ length: LEVELS }, (_, level) => {
  const t = level / (LEVELS - 1);
  const at = t * BRIGHTEST;
  const next = Math.max(1, aurora.findIndex((stop) => stop.at >= at));
  const [from, to] = [aurora[next - 1], aurora[next]];
  if (!from || !to) throw new Error("The color scale needs a color at 0 and at 1.");
  const part = (at - from.at) / (to.at - from.at);
  const tint = smooth(0, 0.4, t);
  const color = [1, 3, 5].map((digit, i) => {
    const [a, b] = [from, to].map((stop) => Number.parseInt(stop.color.slice(digit, digit + 2), 16)) as [number, number];
    const rest = REST.color[i] ?? 0;
    return Math.round(rest + (a + (b - a) * part - rest) * tint);
  });
  return `rgba(${color.join(", ")}, ${(REST.alpha + (0.9 - REST.alpha) * t).toFixed(3)})`;
});

/** One picture of the cloud. The dots of a level are one path, so a picture is a few fills. */
export function drawCloud(pen: CanvasRenderingContext2D, width: number, height: number, seconds: number): void {
  const paths = levelColors.map(() => new Path2D());
  for (const { x, y, radius, level } of dotsAt(width, height, seconds)) {
    const path = paths[Math.round(level * (LEVELS - 1))];
    path?.moveTo(x + radius, y);
    path?.arc(x, y, radius, 0, 2 * Math.PI);
  }
  pen.clearRect(0, 0, width, height);
  paths.forEach((path, level) => {
    pen.fillStyle = levelColors[level] ?? "";
    pen.fill(path);
  });
}
