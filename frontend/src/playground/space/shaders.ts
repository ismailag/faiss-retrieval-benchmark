/**
 * GLSL for the vector space. No shader moves a vertex: positions come from the data, and only
 * size, color and alpha are computed here. Colors arrive as sRGB values and are written
 * unchanged, so the canvas shows the same colors as the CSS.
 */

/** Dataset points: round, soft-edged, sized by perspective within a pixel range, fading with depth. */
export const cloudVertex = /* glsl */ `
attribute float aScanned;
uniform float uWorldSize;
uniform float uPxPerUnit;
uniform float uPixelRatio;
uniform float uOrtho;
uniform vec2 uSizeRange;
uniform vec2 uFade;
uniform float uIvf;
uniform float uAlpha;
uniform float uDim;
uniform vec3 uColor;
uniform vec3 uScannedColor;
varying vec3 vColor;
varying float vAlpha;
void main() {
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  gl_Position = projectionMatrix * mv;
  float dist = max(-mv.z, 1e-6);
  float px = uWorldSize * uPxPerUnit / (uOrtho > 0.5 ? 1.0 : dist);
  float size = clamp(px, uSizeRange.x, uSizeRange.y);
  gl_PointSize = size * uPixelRatio;
  float depth = uOrtho > 0.5 ? 0.0 : smoothstep(uFade.x, uFade.y, dist);
  float scanned = uIvf * aScanned;
  vColor = mix(uColor, uScannedColor, scanned);
  float dim = mix(1.0, uDim, uIvf * (1.0 - aScanned));
  // A point drawn larger than its perspective size would add more light than it should.
  float energy = clamp(px / size, 0.45, 1.0);
  vAlpha = uAlpha * dim * energy * (1.0 - 0.62 * depth);
}
`;

export const cloudFragment = /* glsl */ `
varying vec3 vColor;
varying float vAlpha;
void main() {
  vec2 c = gl_PointCoord * 2.0 - 1.0;
  float r2 = dot(c, c);
  if (r2 > 1.0) discard;
  float soft = 1.0 - smoothstep(0.2, 1.0, r2);
  gl_FragColor = vec4(vColor, vAlpha * soft);
}
`;

/**
 * The projection view's points: colored by score on the Aurora scale, easing from the old score
 * (aFrom) to the new one (aTo) along the scale. A negative score is not known yet and gets a
 * neutral color. STOPS is the scale's length. uGlow 1 draws the soft light around each point, 0 the point itself.
 */
export const auroraVertex = /* glsl */ `
attribute float aFrom;
attribute float aTo;
uniform float uMix;
uniform vec3 uStops[STOPS];
uniform float uStopAt[STOPS];
uniform vec3 uNeutral;
uniform float uWorldSize;
uniform float uPxPerUnit;
uniform float uPixelRatio;
uniform float uOrtho;
uniform vec2 uSizeRange;
uniform vec2 uFade;
uniform float uGlow;
varying vec3 vColor;
varying float vAlpha;
vec3 scale(float score) {
  vec3 color = uStops[0];
  for (int i = 1; i < STOPS; i++) {
    float t = (score - uStopAt[i - 1]) / (uStopAt[i] - uStopAt[i - 1]);
    color = mix(color, uStops[i], clamp(t, 0.0, 1.0));
  }
  return color;
}
void main() {
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  gl_Position = projectionMatrix * mv;
  float dist = max(-mv.z, 1e-6);
  float px = uWorldSize * uPxPerUnit / (uOrtho > 0.5 ? 1.0 : dist);
  float size = clamp(px, uSizeRange.x, uSizeRange.y);
  gl_PointSize = size * uPixelRatio * (uGlow > 0.5 ? 3.4 : 1.0);
  if (aTo < 0.0) vColor = uNeutral;
  else if (aFrom < 0.0) vColor = mix(uNeutral, scale(aTo), uMix);
  else vColor = scale(mix(aFrom, aTo, uMix));
  float depth = uOrtho > 0.5 ? 0.0 : smoothstep(uFade.x, uFade.y, dist);
  vAlpha = (uGlow > 0.5 ? 0.1 : 0.95) * (1.0 - 0.5 * depth);
}
`;

export const auroraFragment = /* glsl */ `
uniform float uGlow;
varying vec3 vColor;
varying float vAlpha;
void main() {
  vec2 c = gl_PointCoord * 2.0 - 1.0;
  float r2 = dot(c, c);
  if (r2 > 1.0) discard;
  float soft = uGlow > 0.5 ? (1.0 - r2) * (1.0 - r2) : 1.0 - smoothstep(0.55, 1.0, r2);
  gl_FragColor = vec4(vColor, vAlpha * soft);
}
`;

/**
 * Result marks, one sprite each: 0 disc, 1 ring, 2 diamond, 3 square, 4 square outline,
 * 5 hover ring, 6 diamond outline. Each shape gets a thin dark outline, so it reads over a bright cluster, and a
 * faint glow in its own color.
 */
export const markVertex = /* glsl */ `
attribute vec3 aColor;
attribute float aShape;
attribute float aAlpha;
attribute float aSize;
uniform float uPixelRatio;
varying vec3 vColor;
varying float vShape;
varying float vAlpha;
varying float vSize;
void main() {
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  gl_Position = projectionMatrix * mv;
  vSize = aSize * uPixelRatio;
  gl_PointSize = vSize;
  vColor = aColor;
  vShape = aShape;
  vAlpha = aAlpha;
}
`;

export const markFragment = /* glsl */ `
uniform vec3 uOutline;
varying vec3 vColor;
varying float vShape;
varying float vAlpha;
varying float vSize;
float shapeDistance(vec2 p, float shape) {
  if (shape < 0.5) return length(p) - 0.32;
  if (shape < 1.5) return abs(length(p) - 0.31) - 0.065;
  if (shape < 2.5) return (abs(p.x) + abs(p.y) - 0.42) * 0.7071;
  if (shape < 3.5) return max(abs(p.x), abs(p.y)) - 0.22;
  if (shape < 4.5) return abs(max(abs(p.x), abs(p.y)) - 0.22) - 0.05;
  if (shape < 5.5) return abs(length(p) - 0.56) - 0.035;
  return abs((abs(p.x) + abs(p.y) - 0.52) * 0.7071) - 0.05;
}
void main() {
  vec2 p = gl_PointCoord * 2.0 - 1.0;
  float aa = 2.0 / vSize;
  float d = shapeDistance(p, vShape);
  float body = 1.0 - smoothstep(-aa, aa, d);
  float hover = step(4.5, vShape) * (1.0 - step(5.5, vShape));
  float edge = 1.0 - smoothstep(-aa, aa, d - 0.09 * (1.0 - hover));
  float outline = max(edge - body, 0.0);
  float glow = (1.0 - smoothstep(0.0, 0.42, d)) * 0.16 * (1.0 - edge) * (1.0 - hover);
  float a = body + outline * 0.78 + glow;
  if (a < 0.003) discard;
  vec3 rgb = (vColor * (body + glow) + uOutline * outline * 0.78) / a;
  gl_FragColor = vec4(rgb, min(a, 1.0) * vAlpha);
}
`;

/**
 * The query: a bright core, a thin ring and a soft halo; uHover brightens, uPulse breathes.
 * uPart 0 draws the halo (under the result marks), 1 the core and ring (over them), so the
 * halo never hides a neighbor that lies close to the query.
 */
export const queryVertex = /* glsl */ `
uniform float uSize;
uniform float uPixelRatio;
varying float vSize;
void main() {
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  vSize = uSize * uPixelRatio;
  gl_PointSize = vSize;
}
`;

export const queryFragment = /* glsl */ `
uniform vec3 uColor;
uniform vec3 uOutline;
uniform float uHover;
uniform float uPulse;
uniform float uPart;
varying float vSize;
void main() {
  vec2 p = gl_PointCoord * 2.0 - 1.0;
  float r = length(p);
  float aa = 2.0 / vSize;
  float core = 1.0 - smoothstep(0.13 - aa, 0.13 + aa, r);
  float coreEdge = 1.0 - smoothstep(0.2 - aa, 0.2 + aa, r);
  float ringRadius = 0.36 + 0.03 * uHover;
  float ring = 1.0 - smoothstep(0.022 + 0.012 * uHover - aa, 0.022 + 0.012 * uHover + aa, abs(r - ringRadius));
  float haloReach = 0.62 + 0.1 * uPulse;
  float halo = (1.0 - smoothstep(0.12, haloReach, r)) * (0.16 + 0.07 * uPulse + 0.08 * uHover);
  float outline = max(coreEdge - core, 0.0);
  float ringAlpha = ring * (0.78 + 0.22 * uHover);
  if (uPart < 0.5) {
    float glow = halo * (1.0 - coreEdge);
    if (glow < 0.003) discard;
    gl_FragColor = vec4(uColor, glow);
    return;
  }
  float a = core + outline * 0.85 + ringAlpha;
  if (a < 0.003) discard;
  vec3 rgb = (uColor * (core + ringAlpha) + uOutline * outline * 0.85) / a;
  gl_FragColor = vec4(rgb, min(a, 1.0));
}
`;

/** The search sphere: nearly clear inside, a soft rim where the surface turns away (Fresnel). */
export const sphereVertex = /* glsl */ `
varying vec3 vNormal;
varying vec3 vView;
void main() {
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  vNormal = normalize(normalMatrix * normal);
  vView = normalize(-mv.xyz);
  gl_Position = projectionMatrix * mv;
}
`;

export const sphereFragment = /* glsl */ `
uniform vec3 uColor;
uniform float uAlpha;
varying vec3 vNormal;
varying vec3 vView;
void main() {
  float facing = abs(dot(normalize(vNormal), normalize(vView)));
  float rim = pow(1.0 - facing, 3.2);
  float a = (0.022 + 0.6 * rim + 0.4 * pow(1.0 - facing, 14.0)) * uAlpha;
  gl_FragColor = vec4(uColor, a);
}
`;

/** The 2-D search circle: a faint disc that brightens towards its edge. */
export const discVertex = /* glsl */ `
varying vec2 vPosition;
void main() {
  vPosition = position.xy;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

export const discFragment = /* glsl */ `
uniform vec3 uColor;
uniform float uAlpha;
varying vec2 vPosition;
void main() {
  float r = length(vPosition);
  float rim = smoothstep(0.5, 1.0, r);
  gl_FragColor = vec4(uColor, (0.03 + 0.15 * pow(rim, 2.6)) * uAlpha);
}
`;

/** Lines with a color and an alpha per vertex. */
export const lineVertex = /* glsl */ `
attribute vec3 aColor;
attribute float aAlpha;
varying vec3 vColor;
varying float vAlpha;
void main() {
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  vColor = aColor;
  vAlpha = aAlpha;
}
`;

export const lineFragment = /* glsl */ `
uniform float uOpacity;
varying vec3 vColor;
varying float vAlpha;
void main() {
  gl_FragColor = vec4(vColor, vAlpha * uOpacity);
}
`;

/**
 * A floor grid with anti-aliased lines. In 3-D it lies in the x-z plane and fades with the
 * distance from the data's center; lines that would crowd closer than a few pixels fade out.
 */
export const gridVertex = /* glsl */ `
varying vec3 vWorld;
void main() {
  vec4 world = modelMatrix * vec4(position, 1.0);
  vWorld = world.xyz;
  gl_Position = projectionMatrix * viewMatrix * world;
}
`;

export const gridFragment = /* glsl */ `
uniform vec3 uColor;
uniform float uStep;
uniform vec3 uCenter;
uniform float uReach;
uniform float uAlpha;
uniform float uPlaneXY;
varying vec3 vWorld;
void main() {
  vec2 position = uPlaneXY > 0.5 ? vWorld.xy : vWorld.xz;
  vec2 coord = position / uStep;
  vec2 width = fwidth(coord);
  vec2 g = abs(fract(coord - 0.5) - 0.5) / max(width, vec2(1e-6));
  float line = 1.0 - min(min(g.x, g.y), 1.0);
  float crowd = 1.0 - smoothstep(0.12, 0.4, max(width.x, width.y));
  vec2 center = uPlaneXY > 0.5 ? uCenter.xy : uCenter.xz;
  float fade = uPlaneXY > 0.5 ? 1.0 : 1.0 - smoothstep(uReach * 0.12, uReach, length(position - center));
  float a = line * crowd * fade * uAlpha;
  if (a < 0.002) discard;
  gl_FragColor = vec4(uColor, a);
}
`;
