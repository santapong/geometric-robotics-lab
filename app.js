/* Geometric Robotics Lab — Desktop Studio Workbench Renderer (Zero Dependencies) */
(() => {
  "use strict";

  // -------------------------------------------------------------------------
  // Theme Helper
  // -------------------------------------------------------------------------
  const cssVar = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const isLight = () => document.documentElement.dataset.theme === "light";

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
    return I3().map((v, i) => v + A*K[i] + B*K2[i]);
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
    if (Math.abs(Math.cos(pitch)) < 1e-6) return [Math.atan2(-R[1], R[4]), pitch, 0];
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
  // HiDPI Responsive Canvas Sizing
  // -------------------------------------------------------------------------
  const prepCanvas = (id) => {
    const canvas = document.getElementById(id);
    const wrap = canvas.parentElement;
    const w = Math.max(120, Math.floor(wrap.clientWidth));
    const h = Math.max(120, Math.floor(wrap.clientHeight));
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = cssVar("--canvas-bg");
    ctx.fillRect(0, 0, w, h);
    return { ctx, w, h };
  };

  // -------------------------------------------------------------------------
  // 3D Projection & Shaded Solid Mesh Renderer (Painter's Algorithm)
  // -------------------------------------------------------------------------
  const camTransform = (p, az, el) => {
    const ca = Math.cos(az), sa = Math.sin(az);
    const ce = Math.cos(el), se = Math.sin(el);
    const x1 = ca * p[0] - sa * p[1];
    const y1 = sa * p[0] + ca * p[1];
    return [x1, ce * y1 - se * p[2], se * y1 + ce * p[2]];
  };

  const projectCam = (pc, cx, cy, scale) => {
    const depth = 4.6 / (4.6 + pc[1] * 0.45);
    return [cx + pc[0] * scale * depth, cy - pc[2] * scale * depth];
  };

  const project = (p, cx, cy, scale, az, el) =>
    projectCam(camTransform(p, az, el), cx, cy, scale);

  const shadeColor = (hex, intensity, alpha = 1.0) => {
    const h = hex.replace("#", "");
    const r = parseInt(h.slice(0, 2), 16), g = parseInt(h.slice(2, 4), 16), b = parseInt(h.slice(4, 6), 16);
    const f = Math.max(0.28, Math.min(1.18, intensity));
    return `rgba(${Math.round(r * f)}, ${Math.round(g * f)}, ${Math.round(b * f)}, ${alpha})`;
  };

  const makeBox = (x0, x1, y0, y1, z0, z1, colors) => {
    const v = [
      [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
      [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
    ];
    return [
      { idx: [1, 2, 6, 5], col: colors.px },
      { idx: [3, 0, 4, 7], col: colors.nx },
      { idx: [2, 3, 7, 6], col: colors.py },
      { idx: [0, 1, 5, 4], col: colors.ny },
      { idx: [4, 5, 6, 7], col: colors.pz },
      { idx: [3, 2, 1, 0], col: colors.nz },
    ].map((d) => ({ verts: d.idx.map((i) => v[i]), color: d.col }));
  };

  const makeGripperMesh = (s = 1.0) => {
    const sc = (arr) => arr.map((f) => ({ color: f.color, verts: f.verts.map((p) => scale3(p, s)) }));
    const wrist = makeBox(-0.78, -0.34, -0.22, 0.22, -0.22, 0.22, {
      px: "#64748b", nx: "#475569", py: "#52657d", ny: "#52657d", pz: "#94a3b8", nz: "#334155",
    });
    const palm = makeBox(-0.34, 0.04, -0.58, 0.58, -0.26, 0.26, {
      px: "#38bdf8", nx: "#0284c7", py: "#0ea5e9", ny: "#0ea5e9", pz: "#7dd3fc", nz: "#0369a1",
    });
    const fingerL = makeBox(0.04, 0.78, 0.28, 0.48, -0.15, 0.15, {
      px: "#ff6b6b", nx: "#b91c1c", py: "#ef4444", ny: "#fb7185", pz: "#fca5a5", nz: "#991b1b",
    });
    const fingerR = makeBox(0.04, 0.78, -0.48, -0.28, -0.15, 0.15, {
      px: "#34d399", nx: "#047857", py: "#6ee7b7", ny: "#10b981", pz: "#a7f3d0", nz: "#065f46",
    });
    const fin = makeBox(-0.28, 0.02, -0.12, 0.12, 0.26, 0.54, {
      px: "#f5a623", nx: "#b45309", py: "#fbbf24", ny: "#d97706", pz: "#fde68a", nz: "#92400e",
    });
    return sc([...wrist, ...palm, ...fingerL, ...fingerR, ...fin]);
  };

  const makeCubeMesh = (s = 0.58) => makeBox(-s, s, -s, s, -s, s, {
    px: "#ff6b6b", nx: "#7f1d1d",
    py: "#34d399", ny: "#065f46",
    pz: "#38bdf8", nz: "#1e3a8a",
  });

  const GRIPPER_LG = makeGripperMesh(1.0);
  const GRIPPER_SM = makeGripperMesh(0.72);
  const CUBE_LG = makeCubeMesh(0.58);
  const CUBE_SM = makeCubeMesh(0.42);

  let activeShape = "gripper";
  const getMesh = (small = false) => activeShape === "cube" ? (small ? CUBE_SM : CUBE_LG) : (small ? GRIPPER_SM : GRIPPER_LG);

  const renderMesh3D = (ctx, mesh, M, origin, cx, cy, scale, az, el, opts = {}) => {
    const alpha = opts.alpha ?? 1.0;
    const edgeColor = opts.edgeColor ?? (isLight() ? `rgba(15,23,42,${0.55 * alpha})` : `rgba(8,14,22,${0.75 * alpha})`);
    const edgeWidth = opts.edgeWidth ?? 1.0;
    const light = normVec3([-0.45, -0.75, 0.65]);

    const faces = mesh.map((f) => {
      const camVerts = f.verts.map((v) => camTransform(add3(origin, mat3Vec(M, v)), az, el));
      const depth = camVerts.reduce((acc, p) => acc + p[1], 0) / camVerts.length;
      const n = normVec3(cross3(sub3(camVerts[1], camVerts[0]), sub3(camVerts[2], camVerts[0])));
      return {
        pts2d: camVerts.map((p) => projectCam(p, cx, cy, scale)),
        depth,
        color: f.color,
        intensity: 0.44 + 0.66 * Math.abs(dot3(n, light)),
      };
    });
    faces.sort((a, b) => b.depth - a.depth);
    ctx.save();
    for (const face of faces) {
      ctx.beginPath();
      face.pts2d.forEach((p, i) => (i === 0 ? ctx.moveTo(p[0], p[1]) : ctx.lineTo(p[0], p[1])));
      ctx.closePath();
      ctx.fillStyle = shadeColor(face.color, face.intensity, alpha);
      ctx.fill();
      ctx.strokeStyle = edgeColor;
      ctx.lineWidth = edgeWidth;
      ctx.stroke();
    }
    ctx.restore();
  };

  const drawSphereGlobe = (ctx, cx, cy, rad, az, el, alpha = 0.24) => {
    const grad = ctx.createRadialGradient(cx - rad * 0.32, cy - rad * 0.32, rad * 0.1, cx, cy, rad);
    if (isLight()) {
      grad.addColorStop(0, "rgba(56, 189, 248, 0.16)");
      grad.addColorStop(0.7, "rgba(148, 163, 184, 0.14)");
      grad.addColorStop(1, "rgba(71, 85, 105, 0.24)");
    } else {
      grad.addColorStop(0, "rgba(56, 189, 248, 0.16)");
      grad.addColorStop(0.65, "rgba(30, 58, 95, 0.18)");
      grad.addColorStop(1, "rgba(8, 14, 24, 0.55)");
    }
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(cx, cy, rad, 0, 2 * Math.PI);
    ctx.fill();

    ctx.save();
    ctx.strokeStyle = isLight() ? `rgba(51, 65, 85, ${alpha})` : `rgba(125, 160, 200, ${alpha})`;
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
    ctx.strokeStyle = isLight() ? "rgba(51,65,85,0.45)" : "rgba(148,178,212,0.5)";
    ctx.lineWidth = 1.4;
    ctx.beginPath(); ctx.arc(cx, cy, rad, 0, 2 * Math.PI); ctx.stroke();
    ctx.restore();
  };

  const drawArrow = (ctx, p0, p1, color, lw = 2.6, label = "") => {
    ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = lw; ctx.lineCap = "round";
    ctx.beginPath(); ctx.moveTo(p0[0], p0[1]); ctx.lineTo(p1[0], p1[1]); ctx.stroke();
    const ang = Math.atan2(p1[1] - p0[1], p1[0] - p0[0]);
    const hl = 9;
    ctx.beginPath();
    ctx.moveTo(p1[0], p1[1]);
    ctx.lineTo(p1[0] - hl * Math.cos(ang - 0.38), p1[1] - hl * Math.sin(ang - 0.38));
    ctx.lineTo(p1[0] - hl * Math.cos(ang + 0.38), p1[1] - hl * Math.sin(ang + 0.38));
    ctx.closePath(); ctx.fill();
    if (label) {
      ctx.font = "bold 12px monospace";
      ctx.fillText(label, p1[0] + 6, p1[1] + 4);
    }
  };

  const drawTriad = (ctx, R, origin3, cx, cy, scale, axisLen, alpha, az, el) => {
    ctx.save(); ctx.globalAlpha = alpha;
    const o = project(origin3, cx, cy, scale, az, el);
    drawArrow(ctx, o, project(add3(origin3, scale3([R[0], R[3], R[6]], axisLen)), cx, cy, scale, az, el), "#ff6b6b", 2.2, alpha > 0.7 ? "x" : "");
    drawArrow(ctx, o, project(add3(origin3, scale3([R[1], R[4], R[7]], axisLen)), cx, cy, scale, az, el), "#34d399", 2.2, alpha > 0.7 ? "y" : "");
    drawArrow(ctx, o, project(add3(origin3, scale3([R[2], R[5], R[8]], axisLen)), cx, cy, scale, az, el), "#38bdf8", 2.2, alpha > 0.7 ? "z" : "");
    ctx.restore();
  };

  // -------------------------------------------------------------------------
  // Camera State, Drag-to-Orbit, Scroll-to-Zoom, Status Bar
  // -------------------------------------------------------------------------
  const DEFAULT_CAMS = {
    topo: { az: 0.65, el: 0.40, zoom: 1.0 },
    lie: { az: 0.35, el: 0.30, zoom: 1.0 },
    s2: { az: 0.66, el: 0.42, zoom: 1.0 },
    cg: { az: 0.62, el: 0.38, zoom: 1.0 },
    flow: { az: 0.45, el: 0.28, zoom: 1.0 },
  };
  const cams = JSON.parse(JSON.stringify(DEFAULT_CAMS));
  const TAB_CAM = { topology: "topo", lie: "lie", manifolds: "s2", tensors: "cg", gallery: "topo" };
  const TAB_NAMES = { topology: "Topology", lie: "Lie Groups", manifolds: "Manifolds", tensors: "Tensors & Flow", gallery: "Verified Plots" };

  let activeTab = "topology";
  let playTimer = null;
  let lieDir = 1;

  const updateStatusBar = (invText) => {
    const c = cams[TAB_CAM[activeTab]];
    const azDeg = Math.round((((c.az * 180 / Math.PI) % 360) + 360) % 360);
    const elDeg = Math.round(c.el * 180 / Math.PI);
    document.getElementById("status-object").textContent = `Object: ${activeShape === "cube" ? "Color Cube" : "Robot Gripper"}`;
    document.getElementById("status-cam").textContent = `Cam: az=${azDeg}° el=${elDeg}° z=${c.zoom.toFixed(2)}×`;
    if (invText) document.getElementById("status-invariant").textContent = invText;
  };

  const bindOrbit = (canvasId, camKey, onChange) => {
    const el = document.getElementById(canvasId);
    let dragging = false, lx = 0, ly = 0;
    el.addEventListener("pointerdown", (e) => {
      dragging = true; lx = e.clientX; ly = e.clientY;
      el.setPointerCapture?.(e.pointerId);
    });
    el.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      cams[camKey].az += (e.clientX - lx) * 0.011;
      cams[camKey].el = Math.max(-1.35, Math.min(1.35, cams[camKey].el + (e.clientY - ly) * 0.011));
      lx = e.clientX; ly = e.clientY;
      if (camKey === "s2") {
        document.getElementById("s2-az").value = Math.round((((cams.s2.az * 180 / Math.PI) % 360) + 360) % 360);
      }
      onChange();
    });
    const end = () => { dragging = false; };
    el.addEventListener("pointerup", end);
    el.addEventListener("pointercancel", end);
    el.addEventListener("wheel", (e) => {
      e.preventDefault();
      const factor = e.deltaY < 0 ? 1.08 : 0.92;
      cams[camKey].zoom = Math.max(0.55, Math.min(2.2, cams[camKey].zoom * factor));
      onChange();
    }, { passive: false });
    el.addEventListener("dblclick", () => {
      cams[camKey] = { ...DEFAULT_CAMS[camKey] };
      if (camKey === "s2") document.getElementById("s2-az").value = 38;
      onChange();
    });
  };

  // -------------------------------------------------------------------------
  // LAB 1: Topology
  // -------------------------------------------------------------------------
  const loopAxis = normVec3([0.2, 0.96, 0.19]);
  const loopData = { R: [], euler: [], quat: [], rot6d: [], ej: [], qj: [], rj: [] };
  for (let i = 0; i <= 360; i++) {
    const R = expSO3(scale3(loopAxis, (i / 360) * 2 * Math.PI));
    loopData.R.push(R);
    loopData.euler.push(so3ToEulerZYX(R));
    loopData.quat.push(so3ToQuat(R, true));
    loopData.rot6d.push(so3ToRot6d(R));
  }
  const vecDiff = (a, b) => Math.hypot(...a.map((v, i) => v - b[i]));
  for (let i = 0; i < 360; i++) {
    loopData.ej.push(vecDiff(loopData.euler[i+1], loopData.euler[i]));
    loopData.qj.push(vecDiff(loopData.quat[i+1], loopData.quat[i]));
    loopData.rj.push(vecDiff(loopData.rot6d[i+1], loopData.rot6d[i]));
  }

  const drawTopology = () => {
    const deg = Number(document.getElementById("topo-angle").value);
    document.getElementById("topo-angle-val").textContent = `${deg}°`;
    const R = loopData.R[deg];

    const v1 = prepCanvas("canvas-topo-3d");
    const cx = v1.w * 0.5, cy = v1.h * 0.52;
    const sc = Math.min(v1.w, v1.h) * 0.34 * cams.topo.zoom;
    const { az, el } = cams.topo;
    drawSphereGlobe(v1.ctx, cx, cy, sc * 1.02, az, el, 0.15);
    const axP = project(scale3(loopAxis, 1.2), cx, cy, sc, az, el);
    const axN = project(scale3(loopAxis, -1.2), cx, cy, sc, az, el);
    v1.ctx.setLineDash([5, 4]); v1.ctx.strokeStyle = cssVar("--sub"); v1.ctx.lineWidth = 1.4;
    v1.ctx.beginPath(); v1.ctx.moveTo(axN[0], axN[1]); v1.ctx.lineTo(axP[0], axP[1]); v1.ctx.stroke();
    v1.ctx.setLineDash([]);
    drawTriad(v1.ctx, I3(), [0, 0, 0], cx, cy, sc, 1.05, 0.25, az, el);
    renderMesh3D(v1.ctx, getMesh(false), R, [0, 0, 0], cx, cy, sc, az, el);
    drawTriad(v1.ctx, R, [0, 0, 0], cx, cy, sc, 1.02, 0.85, az, el);

    // Inspector readouts
    document.getElementById("topo-matrix").innerHTML = R.map((n) => `<span>${n.toFixed(3)}</span>`).join("");
    const e = loopData.euler[deg], q = loopData.quat[deg];
    document.getElementById("topo-metrics").innerHTML = `
      <div class="kv-row"><span>Euler ZYX</span><strong>[${e.map((x) => Math.round(x*180/Math.PI)+"°").join(", ")}]</strong></div>
      <div class="kv-row"><span>Quat w≥0</span><strong>[${q.map((x) => x.toFixed(2)).join(", ")}]</strong></div>
      <div class="kv-row"><span>det(R)</span><strong class="status-good">${det3(R).toFixed(6)}</strong></div>
      <div class="kv-row"><span>‖RᵀR − I‖</span><strong class="status-good">${orthErr3(R).toExponential(1)}</strong></div>
    `;

    // Step-jump plot
    const v2 = prepCanvas("canvas-topo-plot");
    const padL = 46, padR = 16, padT = 20, padB = 30;
    const W = v2.w - padL - padR, H = v2.h - padT - padB;
    const yMin = -2.3, yMax = 1.0;
    const toX = (i) => padL + (i / 360) * W;
    const toY = (val) => padT + ((yMax - Math.max(yMin, Math.min(yMax, Math.log10(Math.max(1e-4, val))))) / (yMax - yMin)) * H;

    v2.ctx.strokeStyle = cssVar("--grid-line"); v2.ctx.lineWidth = 1;
    [-2, -1, 0, 1].forEach((p) => {
      const y = toY(10 ** p);
      v2.ctx.beginPath(); v2.ctx.moveTo(padL, y); v2.ctx.lineTo(padL + W, y); v2.ctx.stroke();
      v2.ctx.fillStyle = cssVar("--sub"); v2.ctx.font = "11px monospace";
      v2.ctx.fillText(`1e${p}`, 8, y + 4);
    });
    const line = (arr, col, lw) => {
      v2.ctx.strokeStyle = col; v2.ctx.lineWidth = lw; v2.ctx.beginPath();
      arr.forEach((val, i) => (i === 0 ? v2.ctx.moveTo(toX(i), toY(val)) : v2.ctx.lineTo(toX(i), toY(val))));
      v2.ctx.stroke();
    };
    line(loopData.ej, cssVar("--bad"), 1.9);
    line(loopData.qj, cssVar("--amber"), 1.9);
    line(loopData.rj, cssVar("--accent"), 2.5);

    const cxP = toX(deg);
    v2.ctx.strokeStyle = cssVar("--text"); v2.ctx.lineWidth = 1.2; v2.ctx.setLineDash([4, 4]);
    v2.ctx.beginPath(); v2.ctx.moveTo(cxP, padT); v2.ctx.lineTo(cxP, padT + H); v2.ctx.stroke();
    v2.ctx.setLineDash([]);
    v2.ctx.fillStyle = cssVar("--sub"); v2.ctx.font = "11px monospace";
    v2.ctx.fillText("0°", padL, v2.h - 10);
    v2.ctx.fillText("180°", padL + W/2 - 14, v2.h - 10);
    v2.ctx.fillText("360°", padL + W - 26, v2.h - 10);

    if (activeTab === "topology") updateStatusBar(`det(R)=${det3(R).toFixed(6)} · orth=${orthErr3(R).toExponential(1)}`);
  };

  // -------------------------------------------------------------------------
  // LAB 2: Lie Groups
  // -------------------------------------------------------------------------
  const Ra = eulerZYXToSO3(-1.15, 0.25, -0.35);
  const Rb = eulerZYXToSO3(1.75, -0.5, 1.05);
  const w_ab = logSO3(mat3Mul(mat3T(Ra), Rb));

  const drawLie = () => {
    const t = Number(document.getElementById("lie-t").value);
    document.getElementById("lie-t-val").textContent = t.toFixed(2);

    const v1 = prepCanvas("canvas-lie-interp");
    const cx = v1.w * 0.5, cy = v1.h * 0.52;
    const sc = Math.min(v1.w * 0.23, v1.h * 0.28) * cams.lie.zoom;
    const { az, el } = cams.lie;
    const mesh = getMesh(true);
    const topZ = 0.65, botZ = -0.68;

    renderMesh3D(v1.ctx, mesh, Ra, [-1.25, 0, topZ], cx, cy, sc, az, el, { alpha: 0.14, edgeColor: "rgba(148,163,184,0.28)" });
    renderMesh3D(v1.ctx, mesh, Rb, [1.25, 0, topZ], cx, cy, sc, az, el, { alpha: 0.14, edgeColor: "rgba(148,163,184,0.28)" });
    renderMesh3D(v1.ctx, mesh, Ra, [-1.25, 0, botZ], cx, cy, sc, az, el, { alpha: 0.14, edgeColor: "rgba(148,163,184,0.28)" });
    renderMesh3D(v1.ctx, mesh, Rb, [1.25, 0, botZ], cx, cy, sc, az, el, { alpha: 0.14, edgeColor: "rgba(148,163,184,0.28)" });

    [[topZ, cssVar("--bad")], [botZ, cssVar("--good")]].forEach(([z, col]) => {
      const p0 = project([-1.25, 0, z], cx, cy, sc, az, el);
      const p1 = project([1.25, 0, z], cx, cy, sc, az, el);
      v1.ctx.save(); v1.ctx.globalAlpha = 0.45; v1.ctx.strokeStyle = col; v1.ctx.lineWidth = 1.4; v1.ctx.setLineDash([4, 4]);
      v1.ctx.beginPath(); v1.ctx.moveTo(p0[0], p0[1]); v1.ctx.lineTo(p1[0], p1[1]); v1.ctx.stroke();
      v1.ctx.restore();
    });

    const Rlin = Ra.map((v, i) => (1 - t) * v + t * Rb[i]);
    const Rlie = mat3Mul(Ra, expSO3(scale3(w_ab, t)));
    const xNow = -1.25 * (1 - t) + 1.25 * t;
    renderMesh3D(v1.ctx, mesh, Rlin, [xNow, 0, topZ], cx, cy, sc, az, el);
    renderMesh3D(v1.ctx, mesh, Rlie, [xNow, 0, botZ], cx, cy, sc, az, el);

    v1.ctx.font = "bold 12px monospace";
    v1.ctx.fillStyle = cssVar("--bad"); v1.ctx.fillText("Naive Linear Blend (squashes!)", 14, 22);
    v1.ctx.fillStyle = cssVar("--good"); v1.ctx.fillText("SE(3) Lie Screw (rigid!)", 14, 40);

    document.getElementById("lie-metrics").innerHTML = `
      <div class="kv-row"><span>Linear det(R)</span><strong class="status-bad">${det3(Rlin).toFixed(3)}</strong></div>
      <div class="kv-row"><span>Linear orthErr</span><strong class="status-bad">${orthErr3(Rlin).toFixed(3)}</strong></div>
      <div class="kv-row"><span>Lie det(R)</span><strong class="status-good">${det3(Rlie).toFixed(6)}</strong></div>
      <div class="kv-row"><span>Lie orthErr</span><strong class="status-good">${orthErr3(Rlie).toExponential(1)}</strong></div>
    `;

    // PoE Arm
    const q1 = Number(document.getElementById("arm-q1").value) * Math.PI / 180;
    const q2 = Number(document.getElementById("arm-q2").value) * Math.PI / 180;
    const q3 = Number(document.getElementById("arm-q3").value) * Math.PI / 180;
    document.getElementById("arm-q1-val").textContent = `${document.getElementById("arm-q1").value}°`;
    document.getElementById("arm-q2-val").textContent = `${document.getElementById("arm-q2").value}°`;
    document.getElementById("arm-q3-val").textContent = `${document.getElementById("arm-q3").value}°`;

    const v2 = prepCanvas("canvas-lie-arm");
    const ox = v2.w * 0.36, oy = v2.h * 0.68;
    const unit = Math.min(v2.w, v2.h) * 0.25;
    const L = [unit * 0.92, unit * 0.76, unit * 0.56];
    const pts = [[ox, oy]];
    let ang = 0;
    for (const q of [q1, q2, q3]) {
      ang += q;
      const prev = pts[pts.length - 1];
      pts.push([prev[0] + L[pts.length - 1] * Math.cos(ang), prev[1] - L[pts.length - 1] * Math.sin(ang)]);
    }
    v2.ctx.strokeStyle = cssVar("--grid-line"); v2.ctx.lineWidth = 1;
    v2.ctx.beginPath(); v2.ctx.moveTo(16, oy); v2.ctx.lineTo(v2.w - 16, oy); v2.ctx.stroke();

    v2.ctx.strokeStyle = cssVar("--accent"); v2.ctx.lineWidth = 8; v2.ctx.lineCap = "round";
    v2.ctx.beginPath();
    pts.forEach((p, i) => (i === 0 ? v2.ctx.moveTo(p[0], p[1]) : v2.ctx.lineTo(p[0], p[1])));
    v2.ctx.stroke();
    pts.forEach((p, i) => {
      v2.ctx.fillStyle = i === 3 ? cssVar("--mint") : cssVar("--text");
      v2.ctx.beginPath(); v2.ctx.arc(p[0], p[1], i === 3 ? 7 : 6, 0, 2 * Math.PI); v2.ctx.fill();
    });
    const ee = pts[3];
    const uX = [Math.cos(ang), -Math.sin(ang)], uY = [-Math.sin(ang), -Math.cos(ang)];
    v2.ctx.strokeStyle = cssVar("--bad"); v2.ctx.lineWidth = 3;
    v2.ctx.beginPath();
    v2.ctx.moveTo(ee[0] + uY[0]*10, ee[1] + uY[1]*10); v2.ctx.lineTo(ee[0] - uY[0]*10, ee[1] - uY[1]*10);
    v2.ctx.moveTo(ee[0] + uY[0]*10, ee[1] + uY[1]*10); v2.ctx.lineTo(ee[0] + uY[0]*10 + uX[0]*16, ee[1] + uY[1]*10 + uX[1]*16);
    v2.ctx.moveTo(ee[0] - uY[0]*10, ee[1] - uY[1]*10); v2.ctx.lineTo(ee[0] - uY[0]*10 + uX[0]*16, ee[1] - uY[1]*10 + uX[1]*16);
    v2.ctx.stroke();

    document.getElementById("arm-metrics").innerHTML = `
      <div class="kv-row"><span>EE x</span><strong>${((ee[0] - ox) / unit).toFixed(2)} m</strong></div>
      <div class="kv-row"><span>EE y</span><strong>${((oy - ee[1]) / unit).toFixed(2)} m</strong></div>
      <div class="kv-row"><span>EE θ</span><strong>${(ang * 180 / Math.PI).toFixed(1)}°</strong></div>
    `;

    if (activeTab === "lie") updateStatusBar(`Linear det=${det3(Rlin).toFixed(3)} │ Lie det=${det3(Rlie).toFixed(6)}`);
  };

  // -------------------------------------------------------------------------
  // LAB 3: Manifolds
  // -------------------------------------------------------------------------
  const s2Log = (x, y) => {
    const c = Math.max(-1, Math.min(1, dot3(x, y)));
    const proj = sub3(y, scale3(x, c)), np = norm3(proj);
    return np < 1e-12 ? [0, 0, 0] : scale3(proj, Math.acos(c) / np);
  };
  const s2Exp = (x, v) => {
    const nv = norm3(v);
    return nv < 1e-12 ? x : add3(scale3(x, Math.cos(nv)), scale3(v, Math.sin(nv) / nv));
  };
  const s2PT = (x, y, w) => {
    const v = s2Log(x, y), nv = norm3(v);
    if (nv < 1e-12) return w;
    const u = scale3(v, 1 / nv), wv = dot3(w, u);
    return add3(sub3(w, scale3(u, wv)), scale3(add3(scale3(x, -Math.sin(nv)), scale3(u, Math.cos(nv))), wv));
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
    const { az, el, zoom } = cams.s2;
    const lon = Number(document.getElementById("s2-lon").value) * Math.PI / 180;
    document.getElementById("s2-az-val").textContent = `${Math.round((((az * 180 / Math.PI) % 360) + 360) % 360)}°`;
    document.getElementById("s2-lon-val").textContent = `${document.getElementById("s2-lon").value}°`;

    const v1 = prepCanvas("canvas-man-s2");
    const cx = v1.w * 0.5, cy = v1.h * 0.52, rad = Math.min(v1.w, v1.h) * 0.37 * zoom;
    drawSphereGlobe(v1.ctx, cx, cy, rad, az, el, 0.28);

    const A = [1, 0, 0], B = [Math.cos(lon), Math.sin(lon), 0], C = [0, 0, 1];
    v1.ctx.fillStyle = "rgba(56, 189, 248, 0.20)";
    v1.ctx.beginPath();
    [[A, B], [B, C], [C, A]].forEach(([p0, p1], eIdx) => {
      for (let i = 0; i < 16; i++) {
        const pr = project(s2Exp(p0, scale3(s2Log(p0, p1), i / 16)), cx, cy, rad, az, el);
        (eIdx === 0 && i === 0) ? v1.ctx.moveTo(pr[0], pr[1]) : v1.ctx.lineTo(pr[0], pr[1]);
      }
    });
    v1.ctx.closePath(); v1.ctx.fill();

    [[A, B], [B, C], [C, A]].forEach(([p0, p1]) => {
      v1.ctx.strokeStyle = cssVar("--accent"); v1.ctx.lineWidth = 2.8; v1.ctx.beginPath();
      for (let i = 0; i <= 24; i++) {
        const pr = project(s2Exp(p0, scale3(s2Log(p0, p1), i / 24)), cx, cy, rad, az, el);
        i === 0 ? v1.ctx.moveTo(pr[0], pr[1]) : v1.ctx.lineTo(pr[0], pr[1]);
      }
      v1.ctx.stroke();
    });

    const w0 = [0, 0, 0.45];
    const w3 = s2PT(C, A, s2PT(B, C, s2PT(A, B, w0)));
    const pA = project(A, cx, cy, rad, az, el);
    drawArrow(v1.ctx, pA, project(add3(A, w0), cx, cy, rad, az, el), cssVar("--good"), 3.0, "w₀");
    drawArrow(v1.ctx, pA, project(add3(A, w3), cx, cy, rad, az, el), cssVar("--bad"), 3.0, "w₃");
    [A, B, C].forEach((pt, idx) => {
      const pr = project(pt, cx, cy, rad, az, el);
      v1.ctx.fillStyle = cssVar("--text");
      v1.ctx.beginPath(); v1.ctx.arc(pr[0], pr[1], 5, 0, 2 * Math.PI); v1.ctx.fill();
      v1.ctx.font = "bold 12px monospace"; v1.ctx.fillText(["A", "B", "C"][idx], pr[0] + 7, pr[1] - 4);
    });

    const hol = Math.acos(Math.max(-1, Math.min(1, dot3(normVec3(w0), normVec3(w3)))));
    document.getElementById("s2-metrics").innerHTML = `
      <div class="kv-row"><span>Holonomy ∠</span><strong class="status-good">${(hol*180/Math.PI).toFixed(1)}° (${hol.toFixed(3)} rad)</strong></div>
      <div class="kv-row"><span>Triangle Area</span><strong>${lon.toFixed(3)} rad</strong></div>
    `;

    // SPD Stiffness Ellipsoids
    const t = Number(document.getElementById("spd-t").value);
    document.getElementById("spd-t-val").textContent = t.toFixed(2);
    const P0 = [5.0, 0, 0, 0.4], P1 = [0.4, 0, 0, 5.0];
    const Pe = P0.map((v, i) => (1 - t) * v + t * P1[i]);
    const Pr = spdGeodesic2(P0, P1, t);

    const v2 = prepCanvas("canvas-man-spd");
    const scE = Math.min(v2.w, v2.h) * 0.165;
    const drawEl = (M, col, fill, lw, dash = []) => {
      const e = eig2x2(M), sx = Math.sqrt(e.l1) * scE, sy = Math.sqrt(e.l2) * scE;
      v2.ctx.save(); v2.ctx.strokeStyle = col; v2.ctx.lineWidth = lw; v2.ctx.setLineDash(dash); v2.ctx.beginPath();
      for (let i = 0; i <= 72; i++) {
        const th = (i / 72) * 2 * Math.PI;
        const px = v2.w * 0.5 + e.v1[0]*sx*Math.cos(th) + e.v2[0]*sy*Math.sin(th);
        const py = v2.h * 0.5 - (e.v1[1]*sx*Math.cos(th) + e.v2[1]*sy*Math.sin(th));
        i === 0 ? v2.ctx.moveTo(px, py) : v2.ctx.lineTo(px, py);
      }
      if (fill) { v2.ctx.fillStyle = fill; v2.ctx.fill(); }
      v2.ctx.stroke(); v2.ctx.restore();
    };
    drawEl(P0, cssVar("--sub"), "rgba(128,128,128,0.08)", 1.3);
    drawEl(P1, cssVar("--sub"), "rgba(128,128,128,0.08)", 1.3);
    drawEl(Pe, cssVar("--bad"), "rgba(224,108,117,0.10)", 2.6, [6, 4]);
    drawEl(Pr, cssVar("--accent"), "rgba(56,189,248,0.18)", 3.0);

    document.getElementById("spd-metrics").innerHTML = `
      <div class="kv-row"><span>Euclidean det(K)</span><strong class="status-bad">${det2(Pe).toFixed(2)}</strong></div>
      <div class="kv-row"><span>Riemannian det(K)</span><strong class="status-good">${det2(Pr).toFixed(2)}</strong></div>
      <div class="kv-row"><span>Endpoints det</span><strong>2.00</strong></div>
    `;

    if (activeTab === "manifolds") updateStatusBar(`Holonomy=${hol.toFixed(3)} rad │ Riem det=${det2(Pr).toFixed(2)}`);
  };

  // -------------------------------------------------------------------------
  // LAB 4: Tensors & SO(3) Bimodal Flow
  // -------------------------------------------------------------------------
  const u0 = [0.95, 0.25, 0.15], v0 = [-0.2, 0.85, 0.45];
  let seed = 42;
  const rand = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
  const randn = () => Math.sqrt(-2 * Math.log(Math.max(1e-7, rand()))) * Math.cos(2 * Math.PI * rand());

  const modeA = expSO3([0, 0, 1.15]), modeB = expSO3([-1.05, 0, 0]);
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

    const v1 = prepCanvas("canvas-ten-cg");
    const cx = v1.w * 0.5, cy = v1.h * 0.52, sc = Math.min(v1.w, v1.h) * 0.34 * cams.cg.zoom;
    const { az, el } = cams.cg;
    drawSphereGlobe(v1.ctx, cx, cy, sc * 0.98, az, el, 0.14);
    renderMesh3D(v1.ctx, getMesh(true), R, [0, 0, 0], cx, cy, sc, az, el, { alpha: 0.45, edgeColor: "rgba(180,210,245,0.45)" });

    const o = project([0, 0, 0], cx, cy, sc, az, el);
    drawArrow(v1.ctx, o, project(l1_base, cx, cy, sc, az, el), "rgba(245,166,35,0.28)", 2.2);
    drawArrow(v1.ctx, o, project(u, cx, cy, sc, az, el), cssVar("--accent"), 3.0, "Ru");
    drawArrow(v1.ctx, o, project(v, cx, cy, sc, az, el), cssVar("--mint"), 3.0, "Rv");
    drawArrow(v1.ctx, o, project(l1_rot, cx, cy, sc, az, el), cssVar("--amber"), 3.4, "l=1");

    document.getElementById("cg-metrics").innerHTML = `
      <div class="kv-row"><span>l=0 (dot)</span><strong>${l0_rot.toFixed(4)}</strong></div>
      <div class="kv-row"><span>l=0 Δ</span><strong class="status-good">${Math.abs(l0_rot - l0_base).toExponential(1)}</strong></div>
      <div class="kv-row"><span>l=1 eq err</span><strong class="status-good">${l1_err.toExponential(1)}</strong></div>
      <div class="kv-row"><span>Power FᵀV</span><strong class="status-good">invariant</strong></div>
    `;

    // 3D SO(3) Bimodal Flow Globe
    const t = Number(document.getElementById("flow-t").value);
    document.getElementById("flow-t-val").textContent = t.toFixed(2);
    const v2 = prepCanvas("canvas-ten-flow");
    const fcx = v2.w * 0.5, fcy = v2.h * 0.52, frad = Math.min(v2.w, v2.h) * 0.36 * cams.flow.zoom;
    const faz = cams.flow.az, fel = cams.flow.el;
    drawSphereGlobe(v2.ctx, fcx, fcy, frad, faz, fel, 0.24);

    [[modeA, cssVar("--mint"), "Mode A", -28, -18], [modeB, cssVar("--amber"), "Mode B", 16, 18]].forEach(([Rm, col, lbl, dx, dy]) => {
      const pr = project([Rm[0], Rm[3], Rm[6]], fcx, fcy, frad, faz, fel);
      v2.ctx.strokeStyle = col; v2.ctx.lineWidth = 2.2;
      v2.ctx.beginPath(); v2.ctx.arc(pr[0], pr[1], 13, 0, 2 * Math.PI); v2.ctx.stroke();
      v2.ctx.fillStyle = col; v2.ctx.font = "bold 11px monospace";
      v2.ctx.fillText(lbl, pr[0] + dx, pr[1] + dy);
    });

    let maxOrth = 0;
    const items = flowParticles.map((p) => {
      const Rt = mat3Mul(p.R0, expSO3(scale3(p.w, t)));
      maxOrth = Math.max(maxOrth, orthErr3(Rt));
      const pos3 = [Rt[0], Rt[3], Rt[6]], zDir = [Rt[2], Rt[5], Rt[8]];
      const pc = camTransform(pos3, faz, fel);
      return { p, pos3, zDir, depth: pc[1], pr: projectCam(pc, fcx, fcy, frad) };
    });
    items.sort((a, b) => b.depth - a.depth);
    items.forEach(({ p, pos3, zDir, depth, pr }) => {
      const col = p.isA ? cssVar("--mint") : cssVar("--amber");
      const tip = project(add3(pos3, scale3(zDir, 0.14)), fcx, fcy, frad, faz, fel);
      v2.ctx.save(); v2.ctx.globalAlpha = depth < 0 ? 0.95 : 0.35;
      v2.ctx.strokeStyle = col; v2.ctx.lineWidth = 1.6;
      v2.ctx.beginPath(); v2.ctx.moveTo(pr[0], pr[1]); v2.ctx.lineTo(tip[0], tip[1]); v2.ctx.stroke();
      v2.ctx.fillStyle = col; v2.ctx.beginPath(); v2.ctx.arc(pr[0], pr[1], 3.5, 0, 2 * Math.PI); v2.ctx.fill();
      v2.ctx.restore();
    });

    document.getElementById("flow-metrics").innerHTML = `
      <div class="kv-row"><span>max ‖RᵀR−I‖</span><strong class="status-good">${maxOrth.toExponential(1)}</strong></div>
      <div class="kv-row"><span>Samples</span><strong>64 oriented frames</strong></div>
    `;

    if (activeTab === "tensors") updateStatusBar(`CG l=1 err=${l1_err.toExponential(1)} │ Flow orth=${maxOrth.toExponential(1)}`);
  };

  // -------------------------------------------------------------------------
  // Navigation, Global Toolbar Controls & Keyboard Shortcuts
  // -------------------------------------------------------------------------
  const drawAll = () => {
    if (activeTab === "topology") drawTopology();
    else if (activeTab === "lie") drawLie();
    else if (activeTab === "manifolds") drawManifolds();
    else if (activeTab === "tensors") drawTensors();
    else updateStatusBar("Gallery: 4 verified Matplotlib plots");
  };

  const setTab = (tab) => {
    activeTab = tab;
    document.querySelectorAll(".nav-item").forEach((b) => b.classList.toggle("active", b.dataset.tab === tab));
    document.querySelectorAll(".stage-view").forEach((s) => s.classList.toggle("active", s.id === `tab-${tab}`));
    document.querySelectorAll(".insp-pane").forEach((p) => p.classList.toggle("active", p.dataset.insp === tab));
    document.getElementById("topbar-module").textContent = TAB_NAMES[tab];
    requestAnimationFrame(drawAll);
  };

  const stopPlay = () => {
    if (!playTimer) return;
    clearInterval(playTimer); playTimer = null;
    document.getElementById("btn-global-play").textContent = "▶ Play";
    document.getElementById("status-text").textContent = "READY";
    document.getElementById("status-dot").classList.remove("playing");
  };

  const togglePlay = () => {
    if (playTimer) { stopPlay(); return; }
    if (activeTab === "manifolds" || activeTab === "gallery") setTab("topology");
    document.getElementById("btn-global-play").textContent = "❚❚ Pause";
    document.getElementById("status-text").textContent = "PLAYING";
    document.getElementById("status-dot").classList.add("playing");
    playTimer = setInterval(() => {
      if (activeTab === "topology") {
        const s = document.getElementById("topo-angle");
        s.value = (Number(s.value) + 2) % 361;
        drawTopology();
      } else if (activeTab === "lie") {
        const s = document.getElementById("lie-t");
        let v = Number(s.value) + 0.015 * lieDir;
        if (v >= 1) { v = 1; lieDir = -1; }
        if (v <= 0) { v = 0; lieDir = 1; }
        s.value = v.toFixed(2);
        drawLie();
      } else if (activeTab === "tensors") {
        const s = document.getElementById("flow-t");
        let v = Number(s.value) + 0.015;
        if (v > 1) v = 0;
        s.value = v.toFixed(2);
        drawTensors();
      }
    }, 30);
  };

  const toggleTheme = () => {
    const next = isLight() ? "dark" : "light";
    document.documentElement.dataset.theme = next;
    document.getElementById("btn-theme").textContent = next === "dark" ? "☀ Light" : "☾ Dark";
    drawAll();
  };

  const resetActiveCam = () => {
    const key = TAB_CAM[activeTab];
    cams[key] = { ...DEFAULT_CAMS[key] };
    if (key === "s2") document.getElementById("s2-az").value = 38;
    drawAll();
  };

  document.querySelectorAll(".nav-item").forEach((b) => b.addEventListener("click", () => setTab(b.dataset.tab)));
  document.querySelectorAll(".seg-btn").forEach((b) => b.addEventListener("click", () => {
    activeShape = b.dataset.shape;
    document.querySelectorAll(".seg-btn").forEach((x) => x.classList.toggle("active", x === b));
    drawAll();
  }));
  document.getElementById("btn-global-play").addEventListener("click", togglePlay);
  document.getElementById("btn-reset-cam").addEventListener("click", resetActiveCam);
  document.getElementById("btn-theme").addEventListener("click", toggleTheme);

  // Inputs
  document.getElementById("topo-angle").addEventListener("input", drawTopology);
  ["lie-t", "arm-q1", "arm-q2", "arm-q3"].forEach((id) => document.getElementById(id).addEventListener("input", drawLie));
  document.getElementById("s2-az").addEventListener("input", (e) => { cams.s2.az = Number(e.target.value) * Math.PI / 180; drawManifolds(); });
  ["s2-lon", "spd-t"].forEach((id) => document.getElementById(id).addEventListener("input", drawManifolds));
  ["cg-yaw", "cg-pitch", "cg-roll", "flow-t"].forEach((id) => document.getElementById(id).addEventListener("input", drawTensors));
  document.getElementById("flow-reset").addEventListener("click", () => { initFlow(); drawTensors(); });

  // Lightbox for Verified Plots
  const lb = document.getElementById("lightbox");
  const closeLb = () => { lb.hidden = true; };
  document.querySelectorAll(".plot-card").forEach((card) => card.addEventListener("click", () => {
    document.getElementById("lb-img").src = card.dataset.full;
    document.getElementById("lb-cap").textContent = card.dataset.caption;
    lb.hidden = false;
  }));
  document.getElementById("lb-close").addEventListener("click", closeLb);
  document.getElementById("lb-btn-close").addEventListener("click", closeLb);

  // Keyboard shortcuts
  window.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT") return;
    if (e.key === "Escape") { closeLb(); return; }
    if (e.key === " ") { e.preventDefault(); togglePlay(); }
    else if (e.key.toLowerCase() === "r") resetActiveCam();
    else if (e.key.toLowerCase() === "t") toggleTheme();
    else if (["1", "2", "3", "4", "5"].includes(e.key)) {
      setTab(["topology", "lie", "manifolds", "tensors", "gallery"][Number(e.key) - 1]);
    }
  });

  // Bind orbit + zoom on all 3D canvases
  bindOrbit("canvas-topo-3d", "topo", drawTopology);
  bindOrbit("canvas-lie-interp", "lie", drawLie);
  bindOrbit("canvas-man-s2", "s2", drawManifolds);
  bindOrbit("canvas-ten-cg", "cg", drawTensors);
  bindOrbit("canvas-ten-flow", "flow", drawTensors);

  window.addEventListener("resize", () => requestAnimationFrame(drawAll));
  drawAll();
})();
