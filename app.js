/* Geometric Robotics Lab — Zero-dependency interactive 3D math & Canvas workbench. */
(() => {
  "use strict";

  // -------------------------------------------------------------------------
  // Linear Algebra & SO(3) / SE(3) Helpers (3x3 row-major arrays of length 9)
  // -------------------------------------------------------------------------
  const add3 = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
  const sub3 = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const scale3 = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
  const dot3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const norm3 = (a) => Math.hypot(a[0], a[1], a[2]);
  const normVec3 = (a) => {
    const n = norm3(a) || 1e-12;
    return [a[0] / n, a[1] / n, a[2] / n];
  };
  const cross3 = (a, b) => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];

  const I3 = () => [1, 0, 0, 0, 1, 0, 0, 0, 1];
  const mat3Mul = (A, B) => [
    A[0]*B[0] + A[1]*B[3] + A[2]*B[6], A[0]*B[1] + A[1]*B[4] + A[2]*B[7], A[0]*B[2] + A[1]*B[5] + A[2]*B[8],
    A[3]*B[0] + A[4]*B[3] + A[5]*B[6], A[3]*B[1] + A[4]*B[4] + A[5]*B[7], A[3]*B[2] + A[4]*B[5] + A[5]*B[8],
    A[6]*B[0] + A[7]*B[3] + A[8]*B[6], A[6]*B[1] + A[7]*B[4] + A[8]*B[7], A[6]*B[2] + A[7]*B[5] + A[8]*B[8],
  ];
  const mat3T = (A) => [A[0], A[3], A[6], A[1], A[4], A[7], A[2], A[5], A[8]];
  const mat3Vec = (A, v) => [
    A[0]*v[0] + A[1]*v[1] + A[2]*v[2],
    A[3]*v[0] + A[4]*v[1] + A[5]*v[2],
    A[6]*v[0] + A[7]*v[1] + A[8]*v[2],
  ];
  const det3 = (A) =>
    A[0]*(A[4]*A[8] - A[5]*A[7]) -
    A[1]*(A[3]*A[8] - A[5]*A[6]) +
    A[2]*(A[3]*A[7] - A[4]*A[6]);
  const orthErr3 = (A) => {
    const P = mat3Mul(mat3T(A), A);
    const I = I3();
    let s = 0;
    for (let i = 0; i < 9; i++) s += (P[i] - I[i]) ** 2;
    return Math.sqrt(s);
  };
  const hat3 = (w) => [0, -w[2], w[1], w[2], 0, -w[0], -w[1], w[0], 0];

  const expSO3 = (w) => {
    const th = norm3(w);
    const K = hat3(w);
    const K2 = mat3Mul(K, K);
    const A = th < 1e-6 ? 1 - th*th/6 : Math.sin(th)/th;
    const B = th < 1e-6 ? 0.5 - th*th/24 : (1 - Math.cos(th))/(th*th);
    const I = I3();
    return I.map((v, i) => v + A*K[i] + B*K2[i]);
  };

  const logSO3 = (R) => {
    const tr = Math.max(-1, Math.min(1, (R[0] + R[4] + R[8] - 1) * 0.5));
    const th = Math.acos(tr);
    if (th < 1e-6) return [0.5*(R[7]-R[5]), 0.5*(R[2]-R[6]), 0.5*(R[3]-R[1])];
    if (Math.PI - th < 1e-4) {
      const ax = [Math.sqrt(Math.max(0, (R[0]+1)*0.5)), Math.sqrt(Math.max(0, (R[4]+1)*0.5)), Math.sqrt(Math.max(0, (R[8]+1)*0.5))];
      let idx = 0;
      if (ax[1] > ax[idx]) idx = 1;
      if (ax[2] > ax[idx]) idx = 2;
      for (let j = 0; j < 3; j++) if (j !== idx && R[j*3 + idx] < 0) ax[j] = -ax[j];
      return scale3(normVec3(ax), th);
    }
    const c = th / (2 * Math.sin(th));
    return [c*(R[7]-R[5]), c*(R[2]-R[6]), c*(R[3]-R[1])];
  };

  const eulerZYXToSO3 = (yaw, pitch, roll) => {
    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    const cp = Math.cos(pitch), sp = Math.sin(pitch);
    const cr = Math.cos(roll), sr = Math.sin(roll);
    return [
      cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr,
      sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr,
      -sp,   cp*sr,            cp*cr,
    ];
  };

  const so3ToEulerZYX = (R) => {
    const sp = Math.max(-1, Math.min(1, -R[6]));
    const pitch = Math.asin(sp);
    const cp = Math.cos(pitch);
    if (Math.abs(cp) < 1e-6) return [Math.atan2(-R[1], R[4]), pitch, 0];
    return [Math.atan2(R[3], R[0]), pitch, Math.atan2(R[7], R[8])];
  };

  const so3ToQuat = (R, canonical = true) => {
    const tr = R[0] + R[4] + R[8];
    let q;
    if (tr > 0) {
      const s = Math.sqrt(tr + 1) * 2;
      q = [0.25*s, (R[7]-R[5])/s, (R[2]-R[6])/s, (R[3]-R[1])/s];
    } else if (R[0] > R[4] && R[0] > R[8]) {
      const s = Math.sqrt(1 + R[0] - R[4] - R[8]) * 2;
      q = [(R[7]-R[5])/s, 0.25*s, (R[1]+R[3])/s, (R[2]+R[6])/s];
    } else if (R[4] > R[8]) {
      const s = Math.sqrt(1 + R[4] - R[0] - R[8]) * 2;
      q = [(R[2]-R[6])/s, (R[1]+R[3])/s, 0.25*s, (R[5]+R[7])/s];
    } else {
      const s = Math.sqrt(1 + R[8] - R[0] - R[4]) * 2;
      q = [(R[3]-R[1])/s, (R[2]+R[6])/s, (R[5]+R[7])/s, 0.25*s];
    }
    const n = Math.hypot(...q) || 1;
    q = q.map((v) => v / n);
    if (canonical && q[0] < 0) q = q.map((v) => -v);
    return q;
  };

  const so3ToRot6d = (R) => [R[0], R[3], R[6], R[1], R[4], R[7]];

  // -------------------------------------------------------------------------
  // 3D Camera Projection & Shaded Solid Mesh Renderer (Painter's Algorithm)
  // -------------------------------------------------------------------------
  const camTransform = (p, az, el) => {
    const ca = Math.cos(az), sa = Math.sin(az);
    const ce = Math.cos(el), se = Math.sin(el);
    const x1 = ca * p[0] - sa * p[1];
    const y1 = sa * p[0] + ca * p[1];
    const z1 = p[2];
    // y2 points INTO the screen (larger = further), z2 points UP
    const y2 = ce * y1 - se * z1;
    const z2 = se * y1 + ce * z1;
    return [x1, y2, z2];
  };

  const projectCam = (pc, cx, cy, scale) => {
    const depth = 4.6 / (4.6 + pc[1] * 0.45);
    return [cx + pc[0] * scale * depth, cy - pc[2] * scale * depth];
  };

  const project = (p, cx, cy, scale, az = 0.65, el = 0.42) =>
    projectCam(camTransform(p, az, el), cx, cy, scale);

  const hexToRgb = (hex) => {
    const h = hex.replace("#", "");
    return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
  };

  const shadeColor = (hex, intensity, alpha = 1.0) => {
    const [r, g, b] = hexToRgb(hex);
    const f = Math.max(0.28, Math.min(1.18, intensity));
    return `rgba(${Math.round(r * f)}, ${Math.round(g * f)}, ${Math.round(b * f)}, ${alpha})`;
  };

  // Build axis-aligned box faces with per-side colors [px, nx, py, ny, pz, nz]
  const makeBox = (x0, x1, y0, y1, z0, z1, colors) => {
    const v = [
      [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
      [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
    ];
    const defs = [
      { idx: [1, 2, 6, 5], col: colors.px }, // +X
      { idx: [3, 0, 4, 7], col: colors.nx }, // -X
      { idx: [2, 3, 7, 6], col: colors.py }, // +Y
      { idx: [0, 1, 5, 4], col: colors.ny }, // -Y
      { idx: [4, 5, 6, 7], col: colors.pz }, // +Z
      { idx: [3, 2, 1, 0], col: colors.nz }, // -Z
    ];
    return defs.map((d) => ({ verts: d.idx.map((i) => v[i]), color: d.col }));
  };

  // Asymmetric 3D Robot Gripper (wrist hub + palm + 2 distinct fingers)
  // Makes every 3D rotation, pitch, roll, flip, AND linear shear unmistakable!
  const makeGripperMesh = (s = 1.0) => {
    const sc = (arr) => arr.map((f) => ({ color: f.color, verts: f.verts.map((p) => scale3(p, s)) }));
    const wrist = makeBox(-0.78, -0.34, -0.22, 0.22, -0.22, 0.22, {
      px: "#64748b", nx: "#475569", py: "#52657d", ny: "#52657d", pz: "#94a3b8", nz: "#334155",
    });
    const palm = makeBox(-0.34, 0.04, -0.58, 0.58, -0.26, 0.26, {
      px: "#38bdf8", nx: "#0284c7", py: "#0ea5e9", ny: "#0ea5e9", pz: "#7dd3fc", nz: "#0369a1",
    });
    // Left finger (+Y): CORAL accent tip so 180° flips are immediately visible!
    const fingerL = makeBox(0.04, 0.78, 0.28, 0.48, -0.15, 0.15, {
      px: "#ff6b6b", nx: "#b91c1c", py: "#ef4444", ny: "#fb7185", pz: "#fca5a5", nz: "#991b1b",
    });
    // Right finger (-Y): MINT accent tip
    const fingerR = makeBox(0.04, 0.78, -0.48, -0.28, -0.15, 0.15, {
      px: "#34d399", nx: "#047857", py: "#6ee7b7", ny: "#10b981", pz: "#a7f3d0", nz: "#065f46",
    });
    // Top dorsal sensor fin (+Z) so roll upside-down is unmistakable!
    const fin = makeBox(-0.28, 0.02, -0.12, 0.12, 0.26, 0.54, {
      px: "#f5a623", nx: "#b45309", py: "#fbbf24", ny: "#d97706", pz: "#fde68a", nz: "#92400e",
    });
    return sc([...wrist, ...palm, ...fingerL, ...fingerR, ...fin]);
  };

  // Classic Color-Coded Cube (each axis pair has distinct warm/cool face)
  const makeCubeMesh = (s = 0.58) => makeBox(-s, s, -s, s, -s, s, {
    px: "#ff6b6b", nx: "#7f1d1d",
    py: "#34d399", ny: "#065f46",
    pz: "#38bdf8", nz: "#1e3a8a",
  });

  const GRIPPER_MESH = makeGripperMesh(1.0);
  const CUBE_MESH = makeCubeMesh(0.58);
  const SMALL_GRIPPER = makeGripperMesh(0.68);
  const getActiveMesh = (small = false) => {
    const sel = document.getElementById("obj-shape");
    if (sel && sel.value === "cube") return small ? makeCubeMesh(0.38) : CUBE_MESH;
    return small ? SMALL_GRIPPER : GRIPPER_MESH;
  };

  const renderMesh3D = (ctx, mesh, M, origin, cx, cy, scale, az, el, opts = {}) => {
    const alpha = opts.alpha ?? 1.0;
    const edgeColor = opts.edgeColor ?? `rgba(10, 16, 24, ${0.75 * alpha})`;
    const edgeWidth = opts.edgeWidth ?? 1.0;
    const wireOnly = opts.wireOnly ?? false;
    const light = normVec3([-0.45, -0.75, 0.65]); // camera-space light (from upper-left-front)

    const faces = mesh.map((f) => {
      const worldVerts = f.verts.map((v) => add3(origin, mat3Vec(M, v)));
      const camVerts = worldVerts.map((w) => camTransform(w, az, el));
      const depth = camVerts.reduce((acc, p) => acc + p[1], 0) / camVerts.length;
      const e1 = sub3(camVerts[1], camVerts[0]);
      const e2 = sub3(camVerts[2], camVerts[0]);
      const n = normVec3(cross3(e1, e2));
      // Two-sided Lambert shading (works even when linear blend inverts det(R)!)
      const ndotl = Math.abs(dot3(n, light));
      const intensity = 0.42 + 0.68 * ndotl;
      const pts2d = camVerts.map((p) => projectCam(p, cx, cy, scale));
      return { pts2d, depth, color: f.color, intensity };
    });

    // Painter's algorithm: draw farthest faces first
    faces.sort((a, b) => b.depth - a.depth);
    ctx.save();
    for (const face of faces) {
      ctx.beginPath();
      face.pts2d.forEach((p, i) => (i === 0 ? ctx.moveTo(p[0], p[1]) : ctx.lineTo(p[0], p[1])));
      ctx.closePath();
      if (!wireOnly) {
        ctx.fillStyle = shadeColor(face.color, face.intensity, alpha);
        ctx.fill();
      }
      ctx.strokeStyle = edgeColor;
      ctx.lineWidth = edgeWidth;
      ctx.stroke();
    }
    ctx.restore();
  };

  const drawSphereGlobe = (ctx, cx, cy, rad, az, el, alpha = 0.25) => {
    // Shaded translucent globe body
    const grad = ctx.createRadialGradient(cx - rad * 0.32, cy - rad * 0.32, rad * 0.1, cx, cy, rad);
    grad.addColorStop(0, "rgba(56, 189, 248, 0.16)");
    grad.addColorStop(0.65, "rgba(30, 58, 95, 0.18)");
    grad.addColorStop(1, "rgba(8, 14, 24, 0.55)");
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(cx, cy, rad, 0, 2 * Math.PI);
    ctx.fill();

    // Latitude / longitude wireframe ribs
    ctx.save();
    ctx.strokeStyle = `rgba(125, 160, 200, ${alpha})`;
    ctx.lineWidth = 0.9;
    [-45, 0, 45].forEach((latDeg) => {
      const lat = latDeg * Math.PI / 180;
      ctx.beginPath();
      for (let i = 0; i <= 48; i++) {
        const lon = (i / 48) * 2 * Math.PI;
        const p = project([Math.cos(lat)*Math.cos(lon), Math.cos(lat)*Math.sin(lon), Math.sin(lat)], cx, cy, rad, az, el);
        i === 0 ? ctx.moveTo(p[0], p[1]) : ctx.lineTo(p[0], p[1]);
      }
      ctx.stroke();
    });
    [0, 60, 120].forEach((lonDeg) => {
      const lon = lonDeg * Math.PI / 180;
      ctx.beginPath();
      for (let i = 0; i <= 48; i++) {
        const lat = (i / 48) * 2 * Math.PI;
        const p = project([Math.cos(lat)*Math.cos(lon), Math.cos(lat)*Math.sin(lon), Math.sin(lat)], cx, cy, rad, az, el);
        i === 0 ? ctx.moveTo(p[0], p[1]) : ctx.lineTo(p[0], p[1]);
      }
      ctx.stroke();
    });
    ctx.strokeStyle = "rgba(148, 178, 212, 0.55)";
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.arc(cx, cy, rad, 0, 2 * Math.PI);
    ctx.stroke();
    ctx.restore();
  };

  const drawArrow = (ctx, p0, p1, color, lw = 2.6, label = "") => {
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = lw;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(p0[0], p0[1]);
    ctx.lineTo(p1[0], p1[1]);
    ctx.stroke();
    const ang = Math.atan2(p1[1] - p0[1], p1[0] - p0[0]);
    const hl = 9;
    ctx.beginPath();
    ctx.moveTo(p1[0], p1[1]);
    ctx.lineTo(p1[0] - hl * Math.cos(ang - 0.38), p1[1] - hl * Math.sin(ang - 0.38));
    ctx.lineTo(p1[0] - hl * Math.cos(ang + 0.38), p1[1] - hl * Math.sin(ang + 0.38));
    ctx.closePath();
    ctx.fill();
    if (label) {
      ctx.font = "bold 12px monospace";
      ctx.fillText(label, p1[0] + 6, p1[1] + 4);
    }
  };

  const clearCanvas = (canvas) => {
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#0d141e";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    return ctx;
  };

  const drawTriad = (ctx, R, origin3, cx, cy, scale, axisLen = 0.85, alpha = 1.0, az = 0.65, el = 0.42) => {
    ctx.save();
    ctx.globalAlpha = alpha;
    const o = project(origin3, cx, cy, scale, az, el);
    const ex = project(add3(origin3, scale3([R[0], R[3], R[6]], axisLen)), cx, cy, scale, az, el);
    const ey = project(add3(origin3, scale3([R[1], R[4], R[7]], axisLen)), cx, cy, scale, az, el);
    const ez = project(add3(origin3, scale3([R[2], R[5], R[8]], axisLen)), cx, cy, scale, az, el);
    drawArrow(ctx, o, ex, "#ff6b6b", 2.2, alpha > 0.7 ? "x" : "");
    drawArrow(ctx, o, ey, "#34d399", 2.2, alpha > 0.7 ? "y" : "");
    drawArrow(ctx, o, ez, "#38bdf8", 2.2, alpha > 0.7 ? "z" : "");
    ctx.restore();
  };

  // Camera orbit state per 3D canvas
  const cams = {
    topo: { az: 0.65, el: 0.40 },
    lie: { az: 0.35, el: 0.30 },
    s2: { az: 0.66, el: 0.42 },
    cg: { az: 0.62, el: 0.38 },
    flow: { az: 0.45, el: 0.28 },
  };

  const bindOrbit = (canvasId, camKey, onChange) => {
    const el = document.getElementById(canvasId);
    let dragging = false, lx = 0, ly = 0;
    const down = (e) => {
      dragging = true;
      lx = e.clientX; ly = e.clientY;
      el.setPointerCapture?.(e.pointerId);
    };
    const move = (e) => {
      if (!dragging) return;
      const dx = e.clientX - lx, dy = e.clientY - ly;
      lx = e.clientX; ly = e.clientY;
      cams[camKey].az += dx * 0.012;
      cams[camKey].el = Math.max(-1.35, Math.min(1.35, cams[camKey].el + dy * 0.012));
      if (camKey === "s2") {
        const deg = (((cams.s2.az * 180 / Math.PI) % 360) + 360) % 360;
        document.getElementById("s2-az").value = Math.round(deg);
      }
      onChange();
    };
    const up = () => { dragging = false; };
    el.addEventListener("pointerdown", down);
    el.addEventListener("pointermove", move);
    el.addEventListener("pointerup", up);
    el.addEventListener("pointercancel", up);
  };

  // -------------------------------------------------------------------------
  // Tab Switching & Shape Toggle
  // -------------------------------------------------------------------------
  const tabs = document.querySelectorAll(".tab");
  const panels = document.querySelectorAll(".lab-panel");
  tabs.forEach((btn) => {
    btn.addEventListener("click", () => {
      tabs.forEach((b) => b.classList.remove("active"));
      panels.forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
      drawAll();
    });
  });

  // -------------------------------------------------------------------------
  // LAB 1: Topology (Closed SO(3) Loop with solid 3D Robot Gripper / Cube)
  // -------------------------------------------------------------------------
  const loopAxis = normVec3([0.2, 0.96, 0.19]);
  const N_LOOP = 361;
  const loopData = { R: [], euler: [], quat: [], rot6d: [], ej: [], qj: [], rj: [] };
  for (let i = 0; i < N_LOOP; i++) {
    const th = (i / 360) * 2 * Math.PI;
    const R = expSO3(scale3(loopAxis, th));
    loopData.R.push(R);
    loopData.euler.push(so3ToEulerZYX(R));
    loopData.quat.push(so3ToQuat(R, true));
    loopData.rot6d.push(so3ToRot6d(R));
  }
  const vecDiffNorm = (a, b) => Math.hypot(...a.map((v, i) => v - b[i]));
  for (let i = 0; i < N_LOOP - 1; i++) {
    loopData.ej.push(vecDiffNorm(loopData.euler[i+1], loopData.euler[i]));
    loopData.qj.push(vecDiffNorm(loopData.quat[i+1], loopData.quat[i]));
    loopData.rj.push(vecDiffNorm(loopData.rot6d[i+1], loopData.rot6d[i]));
  }

  const topoSlider = document.getElementById("topo-angle");
  const topoPlayBtn = document.getElementById("topo-play");
  let topoTimer = null;

  const drawTopology = () => {
    const deg = Number(topoSlider.value);
    document.getElementById("topo-angle-val").textContent = `${deg}°`;
    const R = loopData.R[deg];

    const c1 = document.getElementById("canvas-topo-3d");
    const ctx1 = clearCanvas(c1);
    const { az, el } = cams.topo;
    const cx = 260, cy = 172, sc = 112;

    drawSphereGlobe(ctx1, cx, cy, sc * 1.02, az, el, 0.14);
    // Rotation axis rod
    const axP = project(scale3(loopAxis, 1.2), cx, cy, sc, az, el);
    const axN = project(scale3(loopAxis, -1.2), cx, cy, sc, az, el);
    ctx1.setLineDash([5, 4]);
    ctx1.strokeStyle = "#94a3b8";
    ctx1.lineWidth = 1.6;
    ctx1.beginPath(); ctx1.moveTo(axN[0], axN[1]); ctx1.lineTo(axP[0], axP[1]); ctx1.stroke();
    ctx1.setLineDash([]);

    // Reference ghost axes + solid shaded 3D body!
    drawTriad(ctx1, I3(), [0, 0, 0], cx, cy, sc, 1.05, 0.3, az, el);
    renderMesh3D(ctx1, getActiveMesh(false), R, [0, 0, 0], cx, cy, sc, az, el);
    drawTriad(ctx1, R, [0, 0, 0], cx, cy, sc, 1.02, 0.85, az, el);

    ctx1.fillStyle = "#94a3b8"; ctx1.font = "11px monospace";
    ctx1.fillText("Amber fin = +Z · Coral finger = +Y · Mint finger = −Y", 14, 22);

    const e = loopData.euler[deg];
    const q = loopData.quat[deg];
    document.getElementById("topo-metrics").innerHTML = `
      <span class="pill">Euler: [${e.map((x) => (x*180/Math.PI).toFixed(0)+"°").join(", ")}]</span>
      <span class="pill">Quat w≥0: [${q.map((x) => x.toFixed(2)).join(", ")}]</span>
      <span class="pill">det(R)=${det3(R).toFixed(4)}</span>
    `;

    // Step-jump log plot
    const c2 = document.getElementById("canvas-topo-plot");
    const ctx2 = clearCanvas(c2);
    const padL = 48, padR = 16, padT = 18, padB = 34;
    const W = c2.width - padL - padR, H = c2.height - padT - padB;
    const yMin = -2.3, yMax = 1.0;
    const toX = (i) => padL + (i / 360) * W;
    const toY = (v) => padT + ((yMax - Math.max(yMin, Math.min(yMax, Math.log10(Math.max(1e-4, v))))) / (yMax - yMin)) * H;

    ctx2.strokeStyle = "#1d293a"; ctx2.lineWidth = 1;
    [-2, -1, 0, 1].forEach((p) => {
      const y = toY(10 ** p);
      ctx2.beginPath(); ctx2.moveTo(padL, y); ctx2.lineTo(padL + W, y); ctx2.stroke();
      ctx2.fillStyle = "#7e93ad"; ctx2.font = "11px monospace";
      ctx2.fillText(`1e${p}`, 8, y + 4);
    });
    const plotLine = (arr, color, lw) => {
      ctx2.strokeStyle = color; ctx2.lineWidth = lw;
      ctx2.beginPath();
      arr.forEach((v, i) => (i === 0 ? ctx2.moveTo(toX(i), toY(v)) : ctx2.lineTo(toX(i), toY(v))));
      ctx2.stroke();
    };
    plotLine(loopData.ej, "#ff6b6b", 1.8);
    plotLine(loopData.qj, "#f5a623", 1.8);
    plotLine(loopData.rj, "#38bdf8", 2.4);

    const cxP = toX(deg);
    ctx2.strokeStyle = "#e6edf5"; ctx2.lineWidth = 1.2; ctx2.setLineDash([4, 4]);
    ctx2.beginPath(); ctx2.moveTo(cxP, padT); ctx2.lineTo(cxP, padT + H); ctx2.stroke();
    ctx2.setLineDash([]);
    ctx2.fillStyle = "#7e93ad"; ctx2.font = "11px monospace";
    ctx2.fillText("0°", padL, c2.height - 10);
    ctx2.fillText("180°", padL + W/2 - 12, c2.height - 10);
    ctx2.fillText("360°", padL + W - 26, c2.height - 10);
  };

  topoSlider.addEventListener("input", drawTopology);
  document.getElementById("obj-shape").addEventListener("change", () => drawAll());
  topoPlayBtn.addEventListener("click", () => {
    if (topoTimer) { clearInterval(topoTimer); topoTimer = null; topoPlayBtn.textContent = "Play"; return; }
    topoPlayBtn.textContent = "Pause";
    topoTimer = setInterval(() => {
      topoSlider.value = (Number(topoSlider.value) + 2) % 361;
      drawTopology();
    }, 30);
  });

  // -------------------------------------------------------------------------
  // LAB 2: Lie Groups (Solid 3D Gripper Crushing vs. Rigid SE(3) Screw!)
  // -------------------------------------------------------------------------
  const Ra = eulerZYXToSO3(-1.15, 0.25, -0.35);
  const Rb = eulerZYXToSO3(1.75, -0.5, 1.05);
  const pa = [-1.25, 0.0, 0.0];
  const pb = [1.25, 0.0, 0.0];
  const w_ab = logSO3(mat3Mul(mat3T(Ra), Rb));

  const lieTSlider = document.getElementById("lie-t");
  const liePlayBtn = document.getElementById("lie-play");
  let lieTimer = null;

  const drawLie = () => {
    const t = Number(lieTSlider.value);
    document.getElementById("lie-t-val").textContent = t.toFixed(2);

    const c = document.getElementById("canvas-lie-interp");
    const ctx = clearCanvas(c);
    const { az, el } = cams.lie;
    const cx = 270, cy = 178, sc = 104;
    const mesh = getActiveMesh(true);

    // Ghosted endpoint bodies for both rows
    const topOff = 0.62, botOff = -0.68;
    renderMesh3D(ctx, mesh, Ra, [pa[0], pa[1], topOff], cx, cy, sc, az, el, { alpha: 0.14, edgeColor: "rgba(148,163,184,0.28)" });
    renderMesh3D(ctx, mesh, Rb, [pb[0], pb[1], topOff], cx, cy, sc, az, el, { alpha: 0.14, edgeColor: "rgba(148,163,184,0.28)" });
    renderMesh3D(ctx, mesh, Ra, [pa[0], pa[1], botOff], cx, cy, sc, az, el, { alpha: 0.14, edgeColor: "rgba(148,163,184,0.28)" });
    renderMesh3D(ctx, mesh, Rb, [pb[0], pb[1], botOff], cx, cy, sc, az, el, { alpha: 0.14, edgeColor: "rgba(148,163,184,0.28)" });

    // Guide rails
    [[topOff, "#ff6b6b55"], [botOff, "#34d39955"]].forEach(([z, col]) => {
      const p0 = project([pa[0], 0, z], cx, cy, sc, az, el);
      const p1 = project([pb[0], 0, z], cx, cy, sc, az, el);
      ctx.strokeStyle = col; ctx.lineWidth = 1.4; ctx.setLineDash([4, 4]);
      ctx.beginPath(); ctx.moveTo(p0[0], p0[1]); ctx.lineTo(p1[0], p1[1]); ctx.stroke();
      ctx.setLineDash([]);
    });

    // Linear blend (physically crushes the 3D gripper!) vs. SE(3) Lie screw (perfectly rigid!)
    const Rlin = Ra.map((v, i) => (1 - t) * v + t * Rb[i]);
    const Rlie = mat3Mul(Ra, expSO3(scale3(w_ab, t)));
    const xNow = pa[0] * (1 - t) + pb[0] * t;

    renderMesh3D(ctx, mesh, Rlin, [xNow, 0, topOff], cx, cy, sc, az, el);
    renderMesh3D(ctx, mesh, Rlie, [xNow, 0, botOff], cx, cy, sc, az, el);

    ctx.font = "bold 12px monospace";
    ctx.fillStyle = "#ff6b6b"; ctx.fillText("Naive Linear Blend (top — squashes & shears!)", 16, 22);
    ctx.fillStyle = "#34d399"; ctx.fillText("SE(3) Lie Screw Exp(t·Log) (bottom — stays rigid!)", 16, 40);

    document.getElementById("lie-metrics").innerHTML = `
      <span class="pill" style="border-color:#ff6b6b66">Linear det(R)=${det3(Rlin).toFixed(3)} · orthErr=${orthErr3(Rlin).toFixed(3)}</span>
      <span class="pill" style="border-color:#34d39966">Lie det(R)=${det3(Rlie).toFixed(6)} · orthErr=${orthErr3(Rlie).toExponential(1)}</span>
    `;

    // 3-link planar PoE arm
    const q1 = Number(document.getElementById("arm-q1").value) * Math.PI / 180;
    const q2 = Number(document.getElementById("arm-q2").value) * Math.PI / 180;
    const q3 = Number(document.getElementById("arm-q3").value) * Math.PI / 180;
    document.getElementById("arm-q1-val").textContent = `${document.getElementById("arm-q1").value}°`;
    document.getElementById("arm-q2-val").textContent = `${document.getElementById("arm-q2").value}°`;
    document.getElementById("arm-q3-val").textContent = `${document.getElementById("arm-q3").value}°`;

    const ca = document.getElementById("canvas-lie-arm");
    const ctxa = clearCanvas(ca);
    const L = [80, 66, 48];
    const ox = 200, oy = 205;
    const pts = [[ox, oy]];
    let ang = 0;
    for (const q of [q1, q2, q3]) {
      ang += q;
      const prev = pts[pts.length - 1];
      pts.push([prev[0] + L[pts.length - 1] * Math.cos(ang), prev[1] - L[pts.length - 1] * Math.sin(ang)]);
    }
    ctxa.strokeStyle = "#1f2e42"; ctxa.lineWidth = 1;
    ctxa.beginPath(); ctxa.moveTo(20, oy); ctxa.lineTo(520, oy); ctxa.stroke();

    ctxa.strokeStyle = "#38bdf8"; ctxa.lineWidth = 8; ctxa.lineCap = "round";
    ctxa.beginPath();
    pts.forEach((p, i) => (i === 0 ? ctxa.moveTo(p[0], p[1]) : ctxa.lineTo(p[0], p[1])));
    ctxa.stroke();
    pts.forEach((p, i) => {
      ctxa.fillStyle = i === 3 ? "#34d399" : "#e6edf5";
      ctxa.beginPath(); ctxa.arc(p[0], p[1], i === 3 ? 7 : 6, 0, 2 * Math.PI); ctxa.fill();
    });
    const ee = pts[3];
    // Mini 2D gripper claw at end-effector
    const uX = [Math.cos(ang), -Math.sin(ang)], uY = [-Math.sin(ang), -Math.cos(ang)];
    ctxa.strokeStyle = "#ff6b6b"; ctxa.lineWidth = 3;
    ctxa.beginPath();
    ctxa.moveTo(ee[0] + uY[0]*10, ee[1] + uY[1]*10);
    ctxa.lineTo(ee[0] - uY[0]*10, ee[1] - uY[1]*10);
    ctxa.moveTo(ee[0] + uY[0]*10, ee[1] + uY[1]*10);
    ctxa.lineTo(ee[0] + uY[0]*10 + uX[0]*16, ee[1] + uY[1]*10 + uX[1]*16);
    ctxa.moveTo(ee[0] - uY[0]*10, ee[1] - uY[1]*10);
    ctxa.lineTo(ee[0] - uY[0]*10 + uX[0]*16, ee[1] - uY[1]*10 + uX[1]*16);
    ctxa.stroke();

    const x = (ee[0] - ox) / 100, y = (oy - ee[1]) / 100;
    document.getElementById("arm-metrics").innerHTML = `
      <span class="pill">SE(2) EE: x=${x.toFixed(2)} m, y=${y.toFixed(2)} m, θ=${(ang*180/Math.PI).toFixed(1)}°</span>
      <span class="pill">PoE: e^{[S₁]θ₁}·e^{[S₂]θ₂}·e^{[S₃]θ₃}·M</span>
    `;
  };

  lieTSlider.addEventListener("input", drawLie);
  ["arm-q1", "arm-q2", "arm-q3"].forEach((id) => document.getElementById(id).addEventListener("input", drawLie));
  liePlayBtn.addEventListener("click", () => {
    if (lieTimer) { clearInterval(lieTimer); lieTimer = null; liePlayBtn.textContent = "Play"; return; }
    liePlayBtn.textContent = "Pause";
    let dir = 1;
    lieTimer = setInterval(() => {
      let val = Number(lieTSlider.value) + 0.015 * dir;
      if (val >= 1) { val = 1; dir = -1; }
      if (val <= 0) { val = 0; dir = 1; }
      lieTSlider.value = val.toFixed(2);
      drawLie();
    }, 30);
  });

  // -------------------------------------------------------------------------
  // LAB 3: Manifolds (Shaded 3D Globe S² & SPD Stiffness Ellipsoids)
  // -------------------------------------------------------------------------
  const s2Log = (x, y) => {
    const c = Math.max(-1, Math.min(1, dot3(x, y)));
    const proj = sub3(y, scale3(x, c));
    const np = norm3(proj);
    if (np < 1e-12) return [0, 0, 0];
    return scale3(proj, Math.acos(c) / np);
  };
  const s2Exp = (x, v) => {
    const nv = norm3(v);
    if (nv < 1e-12) return x;
    return add3(scale3(x, Math.cos(nv)), scale3(v, Math.sin(nv) / nv));
  };
  const s2PT = (x, y, w) => {
    const v = s2Log(x, y);
    const nv = norm3(v);
    if (nv < 1e-12) return w;
    const u = scale3(v, 1 / nv);
    const wv = dot3(w, u);
    const diff = sub3(w, scale3(u, wv));
    const rotU = add3(scale3(x, -Math.sin(nv)), scale3(u, Math.cos(nv)));
    return add3(diff, scale3(rotU, wv));
  };

  const eig2x2 = (A) => {
    const tr = A[0] + A[3], det = A[0]*A[3] - A[1]*A[2];
    const disc = Math.sqrt(Math.max(0, tr*tr*0.25 - det));
    const l1 = tr*0.5 + disc, l2 = tr*0.5 - disc;
    let v1 = Math.abs(A[1]) > 1e-12 ? [l1 - A[3], A[1]] : (A[0] >= A[3] ? [1, 0] : [0, 1]);
    const n1 = Math.hypot(v1[0], v1[1]) || 1;
    v1 = [v1[0]/n1, v1[1]/n1];
    return { l1, l2, v1, v2: [-v1[1], v1[0]] };
  };
  const spdFromEig = (l1, l2, v1, v2) => [
    l1*v1[0]*v1[0] + l2*v2[0]*v2[0], l1*v1[0]*v1[1] + l2*v2[0]*v2[1],
    l1*v1[0]*v1[1] + l2*v2[0]*v2[1], l1*v1[1]*v1[1] + l2*v2[1]*v2[1],
  ];
  const spdGeodesic2 = (P, Q, t) => {
    const ep = eig2x2(P);
    const Ph = spdFromEig(Math.sqrt(ep.l1), Math.sqrt(ep.l2), ep.v1, ep.v2);
    const Phi = spdFromEig(1/Math.sqrt(ep.l1), 1/Math.sqrt(ep.l2), ep.v1, ep.v2);
    const mm = (A, B) => [A[0]*B[0]+A[1]*B[2], A[0]*B[1]+A[1]*B[3], A[2]*B[0]+A[3]*B[2], A[2]*B[1]+A[3]*B[3]];
    const ei = eig2x2(mm(mm(Phi, Q), Phi));
    return mm(mm(Ph, spdFromEig(ei.l1**t, ei.l2**t, ei.v1, ei.v2)), Ph);
  };
  const det2 = (A) => A[0]*A[3] - A[1]*A[2];

  const drawManifolds = () => {
    const az = cams.s2.az, el = cams.s2.el;
    const lon = Number(document.getElementById("s2-lon").value) * Math.PI / 180;
    document.getElementById("s2-az-val").textContent = `${Math.round((((az * 180 / Math.PI) % 360) + 360) % 360)}°`;
    document.getElementById("s2-lon-val").textContent = `${document.getElementById("s2-lon").value}°`;

    const c = document.getElementById("canvas-man-s2");
    const ctx = clearCanvas(c);
    const cx = 270, cy = 160, rad = 118;
    drawSphereGlobe(ctx, cx, cy, rad, az, el, 0.28);

    const A = [1, 0, 0], B = [Math.cos(lon), Math.sin(lon), 0], C = [0, 0, 1];
    // Shaded geodesic triangle patch
    ctx.fillStyle = "rgba(56, 189, 248, 0.20)";
    ctx.beginPath();
    const edgePts = [];
    [[A, B], [B, C], [C, A]].forEach(([p0, p1]) => {
      for (let i = 0; i < 16; i++) edgePts.push(s2Exp(p0, scale3(s2Log(p0, p1), i / 16)));
    });
    edgePts.forEach((pt, i) => {
      const pr = project(pt, cx, cy, rad, az, el);
      i === 0 ? ctx.moveTo(pr[0], pr[1]) : ctx.lineTo(pr[0], pr[1]);
    });
    ctx.closePath(); ctx.fill();

    const drawGeo = (p0, p1, color) => {
      ctx.strokeStyle = color; ctx.lineWidth = 2.8;
      ctx.beginPath();
      for (let i = 0; i <= 24; i++) {
        const pr = project(s2Exp(p0, scale3(s2Log(p0, p1), i / 24)), cx, cy, rad, az, el);
        i === 0 ? ctx.moveTo(pr[0], pr[1]) : ctx.lineTo(pr[0], pr[1]);
      }
      ctx.stroke();
    };
    drawGeo(A, B, "#38bdf8"); drawGeo(B, C, "#38bdf8"); drawGeo(C, A, "#38bdf8");

    const w0 = [0, 0, 0.45];
    const w3 = s2PT(C, A, s2PT(B, C, s2PT(A, B, w0)));
    const pA = project(A, cx, cy, rad, az, el);
    drawArrow(ctx, pA, project(add3(A, w0), cx, cy, rad, az, el), "#34d399", 3.0, "w₀");
    drawArrow(ctx, pA, project(add3(A, w3), cx, cy, rad, az, el), "#ff6b6b", 3.0, "w₃");
    [A, B, C].forEach((pt, idx) => {
      const pr = project(pt, cx, cy, rad, az, el);
      ctx.fillStyle = "#e6edf5";
      ctx.beginPath(); ctx.arc(pr[0], pr[1], 5, 0, 2 * Math.PI); ctx.fill();
      ctx.font = "bold 12px monospace"; ctx.fillText(["A", "B", "C"][idx], pr[0] + 7, pr[1] - 4);
    });

    const hol = Math.acos(Math.max(-1, Math.min(1, dot3(normVec3(w0), normVec3(w3)))));
    document.getElementById("s2-metrics").innerHTML = `
      <span class="pill">Holonomy ∠ = ${(hol*180/Math.PI).toFixed(1)}° (${hol.toFixed(3)} rad)</span>
      <span class="pill">Spherical Triangle Area = ${lon.toFixed(3)} rad</span>
    `;

    // SPD Stiffness Ellipsoids
    const t = Number(document.getElementById("spd-t").value);
    document.getElementById("spd-t-val").textContent = t.toFixed(2);
    const P0 = [5.0, 0, 0, 0.4], P1 = [0.4, 0, 0, 5.0];
    const Pe = P0.map((v, i) => (1 - t) * v + t * P1[i]);
    const Pr = spdGeodesic2(P0, P1, t);

    const cs = document.getElementById("canvas-man-spd");
    const ctxs = clearCanvas(cs);
    const drawEllipse = (M, color, fill, lw, dash = []) => {
      const e = eig2x2(M);
      const sx = Math.sqrt(e.l1) * 48, sy = Math.sqrt(e.l2) * 48;
      ctxs.save();
      ctxs.strokeStyle = color; ctxs.lineWidth = lw; ctxs.setLineDash(dash);
      ctxs.beginPath();
      for (let i = 0; i <= 72; i++) {
        const th = (i / 72) * 2 * Math.PI;
        const px = 270 + e.v1[0]*sx*Math.cos(th) + e.v2[0]*sy*Math.sin(th);
        const py = 155 - (e.v1[1]*sx*Math.cos(th) + e.v2[1]*sy*Math.sin(th));
        i === 0 ? ctxs.moveTo(px, py) : ctxs.lineTo(px, py);
      }
      if (fill) { ctxs.fillStyle = fill; ctxs.fill(); }
      ctxs.stroke();
      ctxs.restore();
    };
    drawEllipse(P0, "#4b5e78", "rgba(75,94,120,0.08)", 1.5);
    drawEllipse(P1, "#4b5e78", "rgba(75,94,120,0.08)", 1.5);
    drawEllipse(Pe, "#ff6b6b", "rgba(255,107,107,0.10)", 2.6, [6, 4]);
    drawEllipse(Pr, "#38bdf8", "rgba(56,189,248,0.18)", 3.0);

    ctxs.font = "bold 12px monospace";
    ctxs.fillStyle = "#ff6b6b"; ctxs.fillText("Euclidean (1−t)P₀+tP₁ (dashed)", 16, 24);
    ctxs.fillStyle = "#38bdf8"; ctxs.fillText("Riemannian SPD Geodesic (solid)", 16, 42);

    document.getElementById("spd-metrics").innerHTML = `
      <span class="pill" style="border-color:#ff6b6b66">Euclidean det(K)=${det2(Pe).toFixed(2)}</span>
      <span class="pill" style="border-color:#38bdf866">Riemannian det(K)=${det2(Pr).toFixed(2)}</span>
      <span class="pill">Endpoint det=2.00</span>
    `;
  };

  document.getElementById("s2-az").addEventListener("input", (e) => {
    cams.s2.az = Number(e.target.value) * Math.PI / 180;
    drawManifolds();
  });
  ["s2-lon", "spd-t"].forEach((id) => document.getElementById(id).addEventListener("input", drawManifolds));

  // -------------------------------------------------------------------------
  // LAB 4: Tensors (3D Shaded Body + CG 1⊗1) & 3D SO(3) Bimodal Flow Globe
  // -------------------------------------------------------------------------
  const u0 = [0.95, 0.25, 0.15];
  const v0 = [-0.2, 0.85, 0.45];

  let seed = 42;
  const rand = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
  const randn = () => Math.sqrt(-2 * Math.log(Math.max(1e-7, rand()))) * Math.cos(2 * Math.PI * rand());

  const modeA = expSO3([0, 0, 1.15]);
  const modeB = expSO3([-1.05, 0, 0]);
  let flowParticles = [];
  const initFlow = () => {
    flowParticles = [];
    for (let i = 0; i < 64; i++) {
      const R0 = expSO3([randn() * 0.4, randn() * 0.4, randn() * 0.4]);
      const base = i % 2 === 0 ? modeA : modeB;
      const R1 = mat3Mul(base, expSO3([randn() * 0.09, randn() * 0.09, randn() * 0.09]));
      flowParticles.push({ R0, w: logSO3(mat3Mul(mat3T(R0), R1)), isA: i % 2 === 0 });
    }
  };
  initFlow();

  const flowSlider = document.getElementById("flow-t");
  const flowPlayBtn = document.getElementById("flow-play");
  let flowTimer = null;

  const drawTensors = () => {
    const yaw = Number(document.getElementById("cg-yaw").value) * Math.PI / 180;
    const pitch = Number(document.getElementById("cg-pitch").value) * Math.PI / 180;
    const roll = Number(document.getElementById("cg-roll").value) * Math.PI / 180;
    document.getElementById("cg-yaw-val").textContent = `${document.getElementById("cg-yaw").value}°`;
    document.getElementById("cg-pitch-val").textContent = `${document.getElementById("cg-pitch").value}°`;
    document.getElementById("cg-roll-val").textContent = `${document.getElementById("cg-roll").value}°`;

    const R = eulerZYXToSO3(yaw, pitch, roll);
    const u = mat3Vec(R, u0), v = mat3Vec(R, v0);
    const l0_base = dot3(u0, v0), l0_rot = dot3(u, v);
    const l1_base = cross3(u0, v0), l1_rot = cross3(u, v);
    const l1_err = norm3(sub3(l1_rot, mat3Vec(R, l1_base)));

    const c = document.getElementById("canvas-ten-cg");
    const ctx = clearCanvas(c);
    const { az, el } = cams.cg;
    const cx = 270, cy = 158, sc = 112;
    drawSphereGlobe(ctx, cx, cy, sc * 0.96, az, el, 0.14);

    // Translucent 3D rotated robot gripper showing orientation R directly!
    renderMesh3D(ctx, getActiveMesh(true), R, [0, 0, 0], cx, cy, sc, az, el, { alpha: 0.42, edgeColor: "rgba(180,210,245,0.45)" });

    const o = project([0, 0, 0], cx, cy, sc, az, el);
    drawArrow(ctx, o, project(l1_base, cx, cy, sc, az, el), "rgba(245,166,35,0.3)", 2.2);
    drawArrow(ctx, o, project(u, cx, cy, sc, az, el), "#38bdf8", 3.0, "Ru");
    drawArrow(ctx, o, project(v, cx, cy, sc, az, el), "#34d399", 3.0, "Rv");
    drawArrow(ctx, o, project(l1_rot, cx, cy, sc, az, el), "#f5a623", 3.4, "l=1 (Ru×Rv)");

    document.getElementById("cg-metrics").innerHTML = `
      <span class="pill">l=0 dot: ${l0_rot.toFixed(4)} (Δ=${Math.abs(l0_rot - l0_base).toExponential(1)})</span>
      <span class="pill">l=1 eq err: ${l1_err.toExponential(1)}</span>
      <span class="pill">Power FᵀV: invariant</span>
    `;

    // 3D SO(3) Bimodal Geodesic Flow Globe with oriented mini-wedges
    const t = Number(flowSlider.value);
    document.getElementById("flow-t-val").textContent = t.toFixed(2);
    const cf = document.getElementById("canvas-ten-flow");
    const ctxf = clearCanvas(cf);
    const fcx = 270, fcy = 158, frad = 114;
    const faz = cams.flow.az, fel = cams.flow.el;

    drawSphereGlobe(ctxf, fcx, fcy, frad, faz, fel, 0.24);

    // Draw target mode centers + 3D rings on sphere
    [[modeA, "#34d399", "Mode A", -26, -18], [modeB, "#f5a623", "Mode B", 16, 18]].forEach(([Rm, col, lbl, dx, dy]) => {
      const center = [Rm[0], Rm[3], Rm[6]];
      const pr = project(center, fcx, fcy, frad, faz, fel);
      ctxf.strokeStyle = col; ctxf.lineWidth = 2.2;
      ctxf.beginPath(); ctxf.arc(pr[0], pr[1], 13, 0, 2 * Math.PI); ctxf.stroke();
      ctxf.fillStyle = col; ctxf.font = "bold 11px monospace";
      ctxf.fillText(lbl, pr[0] + dx, pr[1] + dy);
    });

    // Depth-sort flowing oriented mini-arrows (position = body x-axis, tick = body z-axis!)
    let maxOrth = 0;
    const items = flowParticles.map((p) => {
      const Rt = mat3Mul(p.R0, expSO3(scale3(p.w, t)));
      maxOrth = Math.max(maxOrth, orthErr3(Rt));
      const pos3 = [Rt[0], Rt[3], Rt[6]];
      const zDir = [Rt[2], Rt[5], Rt[8]];
      const pc = camTransform(pos3, faz, fel);
      return { p, pos3, zDir, depth: pc[1], pr: projectCam(pc, fcx, fcy, frad) };
    });
    items.sort((a, b) => b.depth - a.depth);
    items.forEach(({ p, pos3, zDir, depth, pr }) => {
      const col = p.isA ? "#34d399" : "#f5a623";
      const alpha = depth < 0 ? 0.95 : 0.35; // front hemisphere bright, back dim!
      const tip = project(add3(pos3, scale3(zDir, 0.14)), fcx, fcy, frad, faz, fel);
      ctxf.save();
      ctxf.globalAlpha = alpha;
      ctxf.strokeStyle = col; ctxf.lineWidth = 1.6;
      ctxf.beginPath(); ctxf.moveTo(pr[0], pr[1]); ctxf.lineTo(tip[0], tip[1]); ctxf.stroke();
      ctxf.fillStyle = col;
      ctxf.beginPath(); ctxf.arc(pr[0], pr[1], 3.4, 0, 2 * Math.PI); ctxf.fill();
      ctxf.restore();
    });

    ctxf.fillStyle = "#8fa3bc"; ctxf.font = "11px monospace";
    ctxf.fillText("3D sphere: dot = R·e₁, tick = R·e₃ (orientation)", 14, 22);

    document.getElementById("flow-metrics").innerHTML = `
      <span class="pill">Lie Euler: Rₜ = R₀·Exp(t·Log(R₀ᵀR₁))</span>
      <span class="pill" style="border-color:#34d39966">max ‖RᵀR−I‖ = ${maxOrth.toExponential(1)}</span>
    `;
  };

  ["cg-yaw", "cg-pitch", "cg-roll", "flow-t"].forEach((id) => document.getElementById(id).addEventListener("input", drawTensors));
  document.getElementById("flow-reset").addEventListener("click", () => { initFlow(); drawTensors(); });
  flowPlayBtn.addEventListener("click", () => {
    if (flowTimer) { clearInterval(flowTimer); flowTimer = null; flowPlayBtn.textContent = "Play"; return; }
    flowPlayBtn.textContent = "Pause";
    flowTimer = setInterval(() => {
      let val = Number(flowSlider.value) + 0.015;
      if (val > 1) val = 0;
      flowSlider.value = val.toFixed(2);
      drawTensors();
    }, 30);
  });

  // Bind drag-to-orbit on all five 3D canvases
  bindOrbit("canvas-topo-3d", "topo", drawTopology);
  bindOrbit("canvas-lie-interp", "lie", drawLie);
  bindOrbit("canvas-man-s2", "s2", drawManifolds);
  bindOrbit("canvas-ten-cg", "cg", drawTensors);
  bindOrbit("canvas-ten-flow", "flow", drawTensors);

  const drawAll = () => {
    drawTopology();
    drawLie();
    drawManifolds();
    drawTensors();
  };
  drawAll();
})();
