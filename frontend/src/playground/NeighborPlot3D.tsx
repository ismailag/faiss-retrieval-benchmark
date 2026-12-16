import { useEffect, useMemo, useRef, useState } from "react";
import {
  BoxGeometry,
  BufferGeometry,
  Color,
  EdgesGeometry,
  Float32BufferAttribute,
  Group,
  LineBasicMaterial,
  LineSegments,
  Mesh,
  MeshBasicMaterial,
  OctahedronGeometry,
  PerspectiveCamera,
  Points,
  PointsMaterial,
  Raycaster,
  Scene,
  SphereGeometry,
  Vector2,
  Vector3,
  WebGLRenderer,
} from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { TransformControls } from "three/addons/controls/TransformControls.js";
import type { PointsResponse, SearchResponse } from "../api";
import type { Palette } from "../theme";
import { ordinal } from "./NeighborPlot";

/**
 * The 3-D playground: exact and approximate search side by side, drawn with three.js. This
 * module is loaded only when the 3-D view is first shown, so the 2-D page does not load
 * three.js. Both panels share one camera, as the 2-D panels share one zoom window.
 */

const DRAG_TOLERANCE_PX = 4;

interface Bounds {
  center: Vector3;
  /** Largest distance of a point from the center. */
  radius: number;
  min: Vector3;
  max: Vector3;
}

function vector(p: readonly number[] | undefined): Vector3 {
  return new Vector3(p?.[0] ?? 0, p?.[1] ?? 0, p?.[2] ?? 0);
}

function boundsOf(points: number[][]): Bounds {
  const min = new Vector3(Infinity, Infinity, Infinity);
  const max = new Vector3(-Infinity, -Infinity, -Infinity);
  const center = new Vector3();
  for (const p of points) {
    const v = vector(p);
    min.min(v);
    max.max(v);
    center.add(v);
  }
  center.divideScalar(Math.max(1, points.length));
  let radius = 0;
  for (const p of points) radius = Math.max(radius, vector(p).distanceTo(center));
  return { center, radius: radius || 1, min, max };
}

/** One camera for both panels, and the render callbacks of the panels that use it. */
interface SharedView {
  camera: PerspectiveCamera;
  target: Vector3;
  renders: Set<() => void>;
  /** Render every panel once, on the next animation frame. */
  invalidate: () => void;
  /** Back to the starting angle and distance. */
  reset: () => void;
}

function createView(bounds: Bounds): SharedView {
  const camera = new PerspectiveCamera(45, 1, bounds.radius / 100, bounds.radius * 50);
  const target = bounds.center.clone();
  const renders = new Set<() => void>();
  let frame = 0;
  const invalidate = () => {
    if (frame) return;
    frame = requestAnimationFrame(() => {
      frame = 0;
      for (const render of renders) render();
    });
  };
  const reset = () => {
    target.copy(bounds.center);
    camera.position
      .copy(bounds.center)
      .add(new Vector3(1.5, 1.1, 1.8).multiplyScalar(bounds.radius));
    camera.lookAt(target);
    invalidate();
  };
  reset();
  return { camera, target, renders, invalidate, reset };
}

/** Free the GPU memory of every object in the group and empty it. */
function clear(group: Group): void {
  for (const child of [...group.children]) {
    child.traverse((object) => {
      if (object instanceof Mesh || object instanceof Points || object instanceof LineSegments) {
        object.geometry.dispose();
        const materials = Array.isArray(object.material) ? object.material : [object.material];
        for (const material of materials) material.dispose();
      }
    });
    group.remove(child);
  }
}

type Mode = "exact" | "approx";

interface PanelProps {
  mode: Mode;
  points: PointsResponse;
  result: SearchResponse | undefined;
  palette: Palette;
  view: SharedView;
  bounds: Bounds;
  onPick: (query: number[]) => void;
}

function Panel3D({ mode, points, result, palette, view, bounds, onPick }: PanelProps) {
  const host = useRef<HTMLDivElement | null>(null);
  const tip = useRef<HTMLDivElement | null>(null);
  const content = useRef<Group | null>(null);
  const handle = useRef<TransformControls | null>(null);
  const cloud = useRef<Points | null>(null);
  const pick = useRef(onPick);
  pick.current = onPick;
  const coordinates = useRef(points.points);
  coordinates.current = points.points;
  const [failed, setFailed] = useState(false);

  // Renderer, camera controls and pointer events: once per panel and shared view.
  useEffect(() => {
    const element = host.current;
    if (!element) return;
    let renderer: WebGLRenderer;
    try {
      renderer = new WebGLRenderer({ antialias: true, alpha: true });
    } catch {
      setFailed(true);
      return;
    }
    renderer.setPixelRatio(window.devicePixelRatio);
    const canvas = renderer.domElement;
    element.prepend(canvas);
    const scene = new Scene();
    const group = new Group();
    scene.add(group);
    content.current = group;

    const orbit = new OrbitControls(view.camera, canvas);
    orbit.target = view.target;
    orbit.update();
    const move = new TransformControls(view.camera, canvas);
    move.setSize(0.8);
    scene.add(move.getHelper());
    handle.current = move;

    const render = () => renderer.render(scene, view.camera);
    view.renders.add(render);
    orbit.addEventListener("change", view.invalidate);
    move.addEventListener("change", view.invalidate);
    move.addEventListener("dragging-changed", (event) => {
      orbit.enabled = !event.value;
      // Search once the query is released, not on every step of the drag.
      if (!event.value && move.object) {
        const { x, y, z } = move.object.position;
        pick.current([x, y, z]);
      }
    });

    const resize = () => {
      const { clientWidth: width, clientHeight: height } = element;
      if (!width || !height) return;
      renderer.setSize(width, height, false);
      view.camera.aspect = width / height;
      view.camera.updateProjectionMatrix();
      view.invalidate();
    };
    const observer = new ResizeObserver(resize);
    observer.observe(element);
    resize();

    const raycaster = new Raycaster();
    raycaster.params.Points = { threshold: bounds.radius * 0.02 };
    raycaster.params.Line = { threshold: bounds.radius * 0.01 };
    const aim = (event: PointerEvent) => {
      const rect = canvas.getBoundingClientRect();
      const ndc = new Vector2(
        ((event.clientX - rect.left) / rect.width) * 2 - 1,
        -((event.clientY - rect.top) / rect.height) * 2 + 1,
      );
      raycaster.setFromCamera(ndc, view.camera);
    };

    let pressedAt: [number, number] | null = null;
    const onDown = (event: PointerEvent) => {
      // A press on the arrows moves the query; it never picks a point behind them.
      pressedAt = move.axis ? null : [event.clientX, event.clientY];
    };
    const onUp = (event: PointerEvent) => {
      const start = pressedAt;
      pressedAt = null;
      if (!start || !cloud.current) return;
      // A drag rotates the view; only a click without movement picks a point.
      if (Math.hypot(event.clientX - start[0], event.clientY - start[1]) > DRAG_TOLERANCE_PX) return;
      aim(event);
      const hit = raycaster.intersectObject(cloud.current)[0];
      const point = hit?.index === undefined ? undefined : coordinates.current[hit.index];
      if (point) pick.current(point);
    };
    const onMove = (event: PointerEvent) => {
      const box = tip.current;
      if (!box) return;
      aim(event);
      const targets = group.children.filter((object) => typeof object.userData.tip === "string");
      const text = raycaster.intersectObjects(targets, false)[0]?.object.userData.tip;
      if (typeof text !== "string") {
        box.hidden = true;
        return;
      }
      const rect = element.getBoundingClientRect();
      box.textContent = text;
      box.style.left = `${event.clientX - rect.left + 12}px`;
      box.style.top = `${event.clientY - rect.top + 12}px`;
      box.hidden = false;
    };
    const onLeave = () => {
      if (tip.current) tip.current.hidden = true;
    };
    canvas.addEventListener("pointerdown", onDown);
    canvas.addEventListener("pointerup", onUp);
    canvas.addEventListener("pointermove", onMove);
    canvas.addEventListener("pointerleave", onLeave);

    return () => {
      canvas.removeEventListener("pointerdown", onDown);
      canvas.removeEventListener("pointerup", onUp);
      canvas.removeEventListener("pointermove", onMove);
      canvas.removeEventListener("pointerleave", onLeave);
      observer.disconnect();
      view.renders.delete(render);
      move.detach();
      move.dispose();
      orbit.dispose();
      clear(group);
      renderer.dispose();
      canvas.remove();
      content.current = null;
      handle.current = null;
      cloud.current = null;
    };
  }, [view, bounds]);

  // What the panel shows: rebuilt for each dataset, result, mode and color scheme.
  useEffect(() => {
    const group = content.current;
    const move = handle.current;
    if (!group || !move) return;
    move.detach();
    clear(group);
    const r = bounds.radius;

    // Points. IVF: the points of the scanned cells are drawn darker.
    const cells = mode === "approx" ? result?.ivf : undefined;
    const scannedCells = new Set(cells?.searched_cells ?? []);
    const dark = new Color(palette.vectorScanned);
    const faint = new Color(palette.vector);
    const positions = new Float32Array(points.points.length * 3);
    const colors = new Float32Array(points.points.length * 3);
    points.points.forEach((p, i) => {
      positions.set([p[0] ?? 0, p[1] ?? 0, p[2] ?? 0], i * 3);
      const color = cells && scannedCells.has(cells.cell_of_point[i] ?? -1) ? dark : faint;
      colors.set([color.r, color.g, color.b], i * 3);
    });
    const geometry = new BufferGeometry();
    geometry.setAttribute("position", new Float32BufferAttribute(positions, 3));
    geometry.setAttribute("color", new Float32BufferAttribute(colors, 3));
    const pointCloud = new Points(
      geometry,
      new PointsMaterial({ size: r * 0.018, vertexColors: true, transparent: true, opacity: 0.6 }),
    );
    group.add(pointCloud);
    cloud.current = pointCloud;

    // A thin box around the points, for depth.
    const size = new Vector3().subVectors(bounds.max, bounds.min);
    const frame = new LineSegments(
      new EdgesGeometry(new BoxGeometry(size.x, size.y, size.z)),
      new LineBasicMaterial({ color: palette.axis }),
    );
    frame.position.addVectors(bounds.min, bounds.max).multiplyScalar(0.5);
    group.add(frame);

    if (result) {
      const query = vector(result.query);
      const markerSize = r * 0.028;
      const marked = (
        ids: number[],
        list: { ids: number[]; distances: number[] },
        status: string,
        make: () => Mesh,
      ) => {
        for (const id of ids) {
          const p = points.points[id];
          if (!p) continue;
          const marker = make();
          marker.position.copy(vector(p));
          const rank = list.ids.indexOf(id);
          const distance = list.distances[rank];
          marker.userData.tip =
            `id ${id}${rank >= 0 ? ` · rank ${rank + 1}` : ""}\n` +
            `distance ${distance === undefined ? "–" : distance.toFixed(4)}\n${status}`;
          group.add(marker);
        }
      };
      const sphere = (scale: number, color: string, wireframe: boolean) => () =>
        new Mesh(
          new SphereGeometry(markerSize * scale, 16, 12),
          new MeshBasicMaterial({ color, wireframe }),
        );

      // The distance of the k-th true neighbor, around the query.
      const kth = result.exact.distances[result.exact.distances.length - 1] ?? 0;
      const shell = new Mesh(
        new SphereGeometry(kth, 32, 16),
        new MeshBasicMaterial({ color: palette.sphere, wireframe: true, transparent: true, opacity: 0.2 }),
      );
      shell.position.copy(query);
      group.add(shell);

      if (mode === "exact") {
        marked(result.exact.ids, result.exact, "true neighbor", sphere(1, palette.correct, false));
      } else {
        marked(result.matched_ids, result.approx, "correct", sphere(1, palette.correct, false));
        marked(
          result.incorrect_ids,
          result.approx,
          "approx-only: not a true neighbor",
          () =>
            new Mesh(
              new OctahedronGeometry(markerSize * 1.3),
              new MeshBasicMaterial({ color: palette.approxOnly }),
            ),
        );
        marked(
          result.missed_ids,
          result.exact,
          "missed: true neighbor not returned",
          sphere(1.4, palette.missed, true),
        );
      }

      // IVF cell centers: hollow boxes, filled for the cells the search scanned.
      if (cells) {
        cells.centroids.forEach((center, cell) => {
          const scanned = cells.searched_cells.indexOf(cell) + 1;
          const box = new Mesh(
            new BoxGeometry(markerSize, markerSize, markerSize),
            new MeshBasicMaterial({ color: palette.centroid, wireframe: scanned === 0 }),
          );
          box.position.copy(vector(center));
          box.userData.tip =
            `cell ${cell} center\n` +
            (scanned ? `scanned, ${ordinal(scanned)} nearest to the query` : "not scanned");
          group.add(box);
        });
      }

      // The query: a 3-D cross that the arrows move.
      const arm = r * 0.07;
      const cross = new Group();
      cross.add(
        new LineSegments(
          new BufferGeometry().setFromPoints([
            new Vector3(-arm, 0, 0),
            new Vector3(arm, 0, 0),
            new Vector3(0, -arm, 0),
            new Vector3(0, arm, 0),
            new Vector3(0, 0, -arm),
            new Vector3(0, 0, arm),
          ]),
          new LineBasicMaterial({ color: palette.query }),
        ),
      );
      cross.position.copy(query);
      group.add(cross);
      move.attach(cross);
    }
    view.invalidate();
  }, [mode, points, result, palette, bounds, view]);

  if (failed) {
    return (
      <div className="banner">
        The 3-D view needs WebGL, which this browser does not provide. The 2-D view still works.
      </div>
    );
  }
  return (
    <div ref={host} className="plot3d" role="img" aria-label={`${mode} search, 3-D view`}>
      <div ref={tip} className="tip3d" hidden />
    </div>
  );
}

export interface Panels3DProps {
  points: PointsResponse;
  result: SearchResponse | undefined;
  palette: Palette;
  titles: { exact: string; approx: string };
  notes: { exact: string; approx: string };
  onPick: (query: number[]) => void;
}

/** Both 3-D panels, with the controls they share. */
export default function Panels3D({ points, result, palette, titles, notes, onPick }: Panels3DProps) {
  const bounds = useMemo(() => boundsOf(points.points), [points]);
  const view = useMemo(() => createView(bounds), [bounds]);
  const shared = { points, result, palette, view, bounds, onPick };
  return (
    <>
      <div className="toolbar">
        <button type="button" onClick={view.reset}>
          Reset view
        </button>
        <span className="note">
          Drag to rotate, scroll to zoom, right-drag to pan; both views move together. Click a
          point to search from it, or drag the arrows of the query.
        </span>
      </div>
      <div className="panels">
        <div className="card">
          <h2>{titles.exact}</h2>
          <p className="note" style={{ margin: 0 }}>
            {notes.exact}
          </p>
          <Panel3D mode="exact" {...shared} />
        </div>
        <div className="card">
          <h2>{titles.approx}</h2>
          <p className="note" style={{ margin: 0 }}>
            {notes.approx}
          </p>
          <Panel3D mode="approx" {...shared} />
        </div>
      </div>
    </>
  );
}
