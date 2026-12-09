/* zenpixels 0.6 + zencodec-media — animated 3D memory-architecture stage.
 *
 * Self-contained, zero-dependency Canvas 2D renderer with a real perspective
 * camera, per-face shading, depth sorting, additive glow pulses and
 * collision-avoiding labels.
 *
 *   window.mountZenpixels3DStage(containerEl, opts) -> controller
 *
 * opts (all optional):
 *   scene     0..3 or 'slab' | 'bands' | 'gainmap' | 'fanout'   (default 0)
 *   autoplay  boolean (default true; forced false under prefers-reduced-motion)
 *   height    fixed canvas CSS height in px (default 360, or 280 when < 560 px wide)
 *
 * controller: { setScene(i), play(), pause(), setProgress(0..1), resetView(), destroy() }
 * Mounting twice on the same container destroys the previous instance first.
 */
(function () {
  'use strict';

  /* ------------------------------------------------------------------ */
  /* Palette & small math helpers                                        */
  /* ------------------------------------------------------------------ */
  function hex(h) { return [parseInt(h.slice(1, 3), 16), parseInt(h.slice(3, 5), 16), parseInt(h.slice(5, 7), 16)]; }
  var PAL = {
    night: '#0d1020', panel: '#181d3a', border: '#2b3260', gold: '#f6c85f', emerald: '#35d893',
    violet: '#c27bff', coral: '#ff5a9c', sky: '#9ad4ff', white: '#eef0f8', dim: '#8a90b8'
  };
  var NIGHT = hex(PAL.night), PANEL = hex(PAL.panel), BORDER = hex(PAL.border), GOLD = hex(PAL.gold),
    EMERALD = hex(PAL.emerald), VIOLET = hex(PAL.violet), CORAL = hex(PAL.coral), SKY = hex(PAL.sky),
    WHITE = hex(PAL.white), DIM = hex(PAL.dim);

  function clamp(v, a, b) { return v < a ? a : v > b ? b : v; }
  function seg(t, a, b) { return clamp((t - a) / (b - a), 0, 1); }
  function ease(t) { return t * t * (3 - 2 * t); }
  function lerp(a, b, t) { return a + (b - a) * t; }
  function mix(a, b, t) { return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]; }
  function scale(c, s) { return [c[0] * s, c[1] * s, c[2] * s]; }
  function rgba(c, a) {
    return 'rgba(' + clamp(Math.round(c[0]), 0, 255) + ',' + clamp(Math.round(c[1]), 0, 255) + ',' +
      clamp(Math.round(c[2]), 0, 255) + ',' + (a === undefined ? 1 : clamp(a, 0, 1).toFixed(3)) + ')';
  }
  function frac(x) { return x - Math.floor(x); }
  function v3lerp(a, b, t) { return [lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)]; }
  function bez(a, c, b, t) { return v3lerp(v3lerp(a, c, t), v3lerp(c, b, t), t); }
  function fmtInt(n) { return String(Math.round(n)).replace(/\B(?=(\d{3})+(?!\d))/g, ','); }

  /* ------------------------------------------------------------------ */
  /* Procedural test frame (sunset over sea) shared by all scenes        */
  /* ------------------------------------------------------------------ */
  function frameRGB(u, v) { // u,v in [0,1], v = 0 top; returns display RGB 0..1
    var hor = 0.58, r, g, b, s;
    if (v < hor) {
      s = v / hor;
      r = 0.10 + 0.86 * s * s; g = 0.11 + 0.42 * s * s; b = 0.36 + 0.16 * s - 0.30 * s * s;
    } else {
      s = (v - hor) / (1 - hor);
      r = 0.07 + 0.22 * (1 - s); g = 0.09 + 0.12 * (1 - s); b = 0.22 + 0.14 * (1 - s);
      var dx = Math.abs(u - 0.68), w = 0.04 + 0.16 * s;
      var refl = Math.max(0, 1 - dx / w) * (1 - 0.55 * s);
      r += 0.85 * refl; g += 0.62 * refl; b += 0.25 * refl;
    }
    var du = u - 0.68, dv = (v - 0.43) * 0.62, d = Math.sqrt(du * du + dv * dv);
    var sun = clamp(1 - d / 0.075, 0, 1), halo = clamp(1 - d / 0.24, 0, 1);
    r += 0.9 * sun + 0.25 * halo * halo; g += 0.85 * sun + 0.18 * halo * halo; b += 0.6 * sun;
    var ridge = hor - 0.06 - 0.14 * Math.exp(-Math.pow((u - 0.18) / 0.14, 2)) - 0.05 * Math.exp(-Math.pow((u - 0.42) / 0.1, 2));
    if (v > ridge && v < hor + 0.02 && u < 0.6) { r = 0.06 + 0.05 * v; g = 0.07 + 0.04 * v; b = 0.14; }
    return [clamp(r, 0, 1), clamp(g, 0, 1), clamp(b, 0, 1)];
  }
  var gridCache = {};
  function frameGrid(nx, ny) { // supersampled 2x2 per cell, rgb + Y/Cb/Cr
    var key = nx + 'x' + ny;
    if (gridCache[key]) return gridCache[key];
    var cells = [];
    for (var j = 0; j < ny; j++) for (var i = 0; i < nx; i++) {
      var acc = [0, 0, 0];
      for (var sj = 0; sj < 2; sj++) for (var si = 0; si < 2; si++) {
        var c = frameRGB((i + 0.25 + 0.5 * si) / nx, (j + 0.25 + 0.5 * sj) / ny);
        acc[0] += c[0] / 4; acc[1] += c[1] / 4; acc[2] += c[2] / 4;
      }
      var Y = 0.2126 * acc[0] + 0.7152 * acc[1] + 0.0722 * acc[2];
      cells.push({ rgb: acc, Y: Y, Cb: clamp((acc[2] - Y) / 1.8556 + 0.5, 0, 1), Cr: clamp((acc[0] - Y) / 1.5748 + 0.5, 0, 1) });
    }
    gridCache[key] = cells;
    return cells;
  }
  function cellRGB255(c) { return [c.rgb[0] * 255, c.rgb[1] * 255, c.rgb[2] * 255]; }
  function lumaRGB(c) { var y = 30 + c.Y * 225; return [y, y, y * 1.02]; }
  var CB_LO = [120, 116, 40], CB_HI = [70, 130, 255], CR_LO = [30, 140, 130], CR_HI = [255, 90, 140];
  function cbRGB(c) { return mix(CB_LO, CB_HI, c.Cb * 1.6 - 0.3); }
  function crRGB(c) { return mix(CR_LO, CR_HI, c.Cr * 1.6 - 0.3); }

  /* ------------------------------------------------------------------ */
  /* Perspective renderer: depth-sorted faces, lines, glows, labels      */
  /* ------------------------------------------------------------------ */
  var LIGHT = (function () { var l = [-0.35, 0.85, -0.45], n = Math.hypot(l[0], l[1], l[2]); return [l[0] / n, l[1] / n, l[2] / n]; })();

  function Renderer(ctx) {
    this.ctx = ctx; this.items = []; this.glows = []; this.labels = []; this.seq = 0;
    this.W = 1; this.H = 1; this.f = 1; this.D = 16; this.small = false;
  }
  Renderer.prototype.setup = function (W, H, cam, sc) {
    this.W = W; this.H = H; this.items.length = 0; this.glows.length = 0; this.labels.length = 0; this.seq = 0;
    this.small = W < 520;
    var D = this.D = 18;
    var fr = (this.small && sc.small) || sc, ext = fr.extent, ctr = fr.center, pad = this.small ? 0.97 : 0.9;
    this.f = Math.min(W * pad / ext[0], H * 0.86 / ext[1]) * D * (cam.zoom || 1);
    this.tx = ctr[0]; this.ty = ctr[1]; this.tz = ctr[2];
    this.cy = Math.cos(cam.yaw); this.sy = Math.sin(cam.yaw);
    this.cp = Math.cos(cam.pitch); this.sp = Math.sin(cam.pitch);
    this.ox = W / 2; this.oy = H / 2 + (this.small ? 6 : 4);
    this.cam = [this.tx + D * this.cp * this.sy, this.ty + D * this.sp, this.tz - D * this.cp * this.cy];
  };
  Renderer.prototype.P = function (p) {
    var x = p[0] - this.tx, y = p[1] - this.ty, z = p[2] - this.tz;
    var cx = x * this.cy + z * this.sy, cz0 = -x * this.sy + z * this.cy;
    var cyv = y * this.cp + cz0 * this.sp, cz = -y * this.sp + cz0 * this.cp;
    var d = this.D + cz; if (d < 0.6) d = 0.6;
    return [this.ox + this.f * cx / d, this.oy - this.f * cyv / d, d];
  };
  Renderer.prototype.depth = function (p) {
    var x = p[0] - this.tx, y = p[1] - this.ty, z = p[2] - this.tz;
    var cz0 = -x * this.sy + z * this.cy;
    return this.D - y * this.sp + cz0 * this.cp;
  };
  /* Filled polygon. o: { stroke, sa, lw, dash, flat, cull, key, glowEdge } */
  Renderer.prototype.poly = function (pts, col, a, o) {
    o = o || {};
    var p0 = pts[0], p1 = pts[1], p2 = pts[pts.length - 1];
    var ux = p1[0] - p0[0], uy = p1[1] - p0[1], uz = p1[2] - p0[2];
    var vx = p2[0] - p0[0], vy = p2[1] - p0[1], vz = p2[2] - p0[2];
    var n = [uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx];
    var nl = Math.hypot(n[0], n[1], n[2]) || 1; n = [n[0] / nl, n[1] / nl, n[2] / nl];
    var tc = [this.cam[0] - p0[0], this.cam[1] - p0[1], this.cam[2] - p0[2]];
    var facing = n[0] * tc[0] + n[1] * tc[1] + n[2] * tc[2];
    if (o.normal) facing = o.normal[0] * tc[0] + o.normal[1] * tc[1] + o.normal[2] * tc[2];
    if (o.cull && facing <= 0) return;
    if (!o.normal && facing < 0) n = [-n[0], -n[1], -n[2]];
    var nn = o.normal || n;
    var sh = o.flat ? 1 : 0.58 + 0.5 * Math.max(0, nn[0] * LIGHT[0] + nn[1] * LIGHT[1] + nn[2] * LIGHT[2]);
    var sp = [], dsum = 0;
    for (var i = 0; i < pts.length; i++) { var q = this.P(pts[i]); sp.push(q); dsum += q[2]; }
    this.items.push({
      t: 0, pts: sp, k: o.key !== undefined ? o.key : dsum / pts.length, s: this.seq++,
      fill: col ? rgba(scale(col, sh), a) : null,
      stroke: o.stroke ? rgba(o.stroke, o.sa === undefined ? Math.min(1, a + 0.3) : o.sa) : null,
      lw: o.lw || 1, dash: o.dash || null
    });
  };
  Renderer.prototype.line = function (a, b, col, alpha, lw, dash, key) {
    var pa = this.P(a), pb = this.P(b);
    this.items.push({ t: 1, pts: [pa, pb], k: key !== undefined ? key : (pa[2] + pb[2]) / 2, s: this.seq++,
      stroke: rgba(col, alpha), lw: lw || 1, dash: dash || null });
  };
  Renderer.prototype.polyline = function (pts, col, alpha, lw, dash) {
    var sp = [], ds = 0;
    for (var i = 0; i < pts.length; i++) { var q = this.P(pts[i]); sp.push(q); ds += q[2]; }
    this.items.push({ t: 1, pts: sp, k: ds / pts.length, s: this.seq++, stroke: rgba(col, alpha), lw: lw || 1, dash: dash || null });
  };
  /* Axis-aligned box from min corner; faces culled & drawn as a group. */
  Renderer.prototype.box = function (x, y, z, w, h, d, col, a, o) {
    o = o || {};
    var X = x + w, Y = y + h, Z = z + d;
    var key = this.depth([x + w / 2, y + h / 2, z + d / 2]);
    var faces = [
      [[x, y, z], [X, y, z], [X, Y, z], [x, Y, z], [0, 0, -1]],
      [[X, y, Z], [x, y, Z], [x, Y, Z], [X, Y, Z], [0, 0, 1]],
      [[x, y, Z], [x, y, z], [x, Y, z], [x, Y, Z], [-1, 0, 0]],
      [[X, y, z], [X, y, Z], [X, Y, Z], [X, Y, z], [1, 0, 0]],
      [[x, Y, z], [X, Y, z], [X, Y, Z], [x, Y, Z], [0, 1, 0]],
      [[x, y, Z], [X, y, Z], [X, y, z], [x, y, z], [0, -1, 0]]
    ];
    for (var i = 0; i < 6; i++) {
      var F = faces[i];
      this.poly([F[0], F[1], F[2], F[3]], col, a, { normal: F[4], cull: true, key: key, stroke: o.stroke, sa: o.sa, lw: o.lw, dash: o.dash });
    }
  };
  Renderer.prototype.wireBox = function (x, y, z, w, h, d, col, a, dash) {
    var X = x + w, Y = y + h, Z = z + d;
    var c = [[x, y, z], [X, y, z], [X, Y, z], [x, Y, z], [x, y, Z], [X, y, Z], [X, Y, Z], [x, Y, Z]];
    var e = [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]];
    for (var i = 0; i < e.length; i++) this.line(c[e[i][0]], c[e[i][1]], col, a, 1.2, dash);
  };
  /* Image card: 4 world corners (TL, TR, BR, BL), nx*ny cells; drawn as one group. */
  Renderer.prototype.card = function (C, nx, ny, cellFn, o) {
    o = o || {};
    var ctr = v3lerp(v3lerp(C[0], C[1], 0.5), v3lerp(C[3], C[2], 0.5), 0.5);
    var key = this.depth(ctr) + (o.bias || 0);
    var alpha = o.alpha === undefined ? 1 : o.alpha;
    if (alpha <= 0.002) return;
    this.poly([C[0], C[1], C[2], C[3]], PANEL, 0.85 * alpha, { key: key, stroke: o.edge || BORDER, sa: 0.95 * alpha, lw: o.lw || 1.4, flat: true });
    function at(u, v) { return v3lerp(v3lerp(C[0], C[1], u), v3lerp(C[3], C[2], u), v); }
    var gap = o.gap === undefined ? 0.06 : o.gap;
    for (var j = 0; j < ny; j++) for (var i = 0; i < nx; i++) {
      var r = cellFn(i, j); if (!r) continue;
      var u0 = (i + gap) / nx, u1 = (i + 1 - gap) / nx, v0 = (j + gap) / ny, v1 = (j + 1 - gap) / ny;
      this.poly([at(u0, v0), at(u1, v0), at(u1, v1), at(u0, v1)], r[0], r[1] * alpha, { key: key, flat: true });
    }
    if (o.after) o.after(at, key);
  };
  Renderer.prototype.glow = function (p, r, col, a) {
    var q = this.P(p);
    this.glows.push({ x: q[0], y: q[1], r: r * Math.min(1.6, Math.max(0.55, this.D / q[2])) * (this.small ? 0.8 : 1), col: col, a: a });
  };
  /* Label anchored at a world point. o: { pri (0..3), dx, dy, align, size, bold, fg } */
  Renderer.prototype.label = function (p, text, col, o) {
    o = o || {};
    var q = this.P(p);
    this.labels.push({ x: q[0] + (o.dx || 0), y: q[1] + (o.dy || 0), ax: q[0], ay: q[1], text: text, col: col,
      pri: o.pri === undefined ? 1 : o.pri, m: o.m, align: o.align || 'center', alpha: o.alpha === undefined ? 1 : o.alpha, lead: !!o.lead });
  };
  Renderer.prototype.flush = function () {
    var ctx = this.ctx, it = this.items, i, j;
    it.sort(function (a, b) { return b.k - a.k || a.s - b.s; });
    ctx.lineJoin = 'round'; ctx.lineCap = 'round';
    for (i = 0; i < it.length; i++) {
      var o = it[i], pts = o.pts;
      ctx.beginPath(); ctx.moveTo(pts[0][0], pts[0][1]);
      for (j = 1; j < pts.length; j++) ctx.lineTo(pts[j][0], pts[j][1]);
      if (o.t === 0) { ctx.closePath(); if (o.fill) { ctx.fillStyle = o.fill; ctx.fill(); } }
      if (o.stroke) {
        ctx.setLineDash(o.dash || []); ctx.lineWidth = o.lw; ctx.strokeStyle = o.stroke; ctx.stroke();
      }
    }
    ctx.setLineDash([]);
    ctx.globalCompositeOperation = 'lighter';
    for (i = 0; i < this.glows.length; i++) {
      var g = this.glows[i];
      if (g.a <= 0.01) continue;
      var grd = ctx.createRadialGradient(g.x, g.y, 0, g.x, g.y, g.r);
      grd.addColorStop(0, rgba(mix(g.col, WHITE, 0.55), g.a));
      grd.addColorStop(0.28, rgba(g.col, g.a * 0.7));
      grd.addColorStop(1, rgba(g.col, 0));
      ctx.fillStyle = grd; ctx.beginPath(); ctx.arc(g.x, g.y, g.r, 0, Math.PI * 2); ctx.fill();
    }
    ctx.globalCompositeOperation = 'source-over';
    this.drawLabels();
  };
  Renderer.prototype.drawLabels = function () {
    var ctx = this.ctx, W = this.W, H = this.H, small = this.small;
    var fs = small ? 10 : 11, lh = fs + 8, padX = small ? 5 : 6;
    var minPri = small ? 2 : 1;
    ctx.font = '600 ' + fs + 'px ui-monospace, SFMono-Regular, Menlo, Consolas, "Liberation Mono", monospace';
    ctx.textBaseline = 'middle';
    var L = this.labels.slice().sort(function (a, b) { return b.pri - a.pri; });
    var placed = [];
    function hit(r) {
      for (var k = 0; k < placed.length; k++) {
        var p = placed[k];
        if (r.x < p.x + p.w + 3 && r.x + r.w + 3 > p.x && r.y < p.y + p.h + 2 && r.y + r.h + 2 > p.y) return true;
      }
      return false;
    }
    var tries = [0, -1, 1, -2, 2, -3, 3];
    for (var i = 0; i < L.length; i++) {
      var lb = L[i];
      if (small ? (lb.m === false || (lb.pri < minPri && lb.m !== true)) : lb.pri < minPri) continue;
      if (lb.alpha <= 0.03) continue;
      var tw = ctx.measureText(lb.text).width, w = tw + padX * 2;
      if (w > W - 8) continue;
      var x0 = lb.align === 'left' ? lb.x : lb.align === 'right' ? lb.x - w : lb.x - w / 2;
      x0 = clamp(x0, 4, W - 4 - w);
      var rect = null;
      for (var k = 0; k < tries.length; k++) {
        var r = { x: x0, y: clamp(lb.y - lh / 2 + tries[k] * (lh + 2), 3, H - lh - 3), w: w, h: lh };
        if (!hit(r)) { rect = r; break; }
      }
      if (!rect) continue;
      placed.push(rect);
      var cy = rect.y + rect.h / 2, moved = Math.abs(cy - lb.y) > 2;
      ctx.globalAlpha = lb.alpha;
      if (lb.lead || moved) {
        ctx.strokeStyle = rgba(lb.col, 0.55); ctx.lineWidth = 1; ctx.beginPath();
        ctx.moveTo(lb.ax, lb.ay); ctx.lineTo(clamp(lb.ax, rect.x, rect.x + rect.w), cy < lb.ay ? rect.y + rect.h : rect.y); ctx.stroke();
        ctx.fillStyle = rgba(lb.col, 0.9); ctx.beginPath(); ctx.arc(lb.ax, lb.ay, 2, 0, Math.PI * 2); ctx.fill();
      }
      ctx.fillStyle = 'rgba(13,16,32,0.86)';
      ctx.strokeStyle = rgba(lb.col, 0.7); ctx.lineWidth = 1;
      ctx.beginPath();
      if (ctx.roundRect) ctx.roundRect(rect.x + 0.5, rect.y + 0.5, rect.w - 1, rect.h - 1, 5); else ctx.rect(rect.x + 0.5, rect.y + 0.5, rect.w - 1, rect.h - 1);
      ctx.fill(); ctx.stroke();
      ctx.fillStyle = rgba(mix(lb.col, WHITE, 0.35), 1);
      ctx.textAlign = 'left';
      ctx.fillText(lb.text, rect.x + padX, cy + 0.5);
      ctx.globalAlpha = 1;
    }
  };
  /* Faint floor grid for depth cues. */
  function floorGrid(R, y, x0, x1, z0, z1, step, a) {
    var x, z;
    for (x = x0; x <= x1 + 1e-6; x += step) R.line([x, y, z0], [x, y, z1], BORDER, a, 1, null, 1e9);
    for (z = z0; z <= z1 + 1e-6; z += step) R.line([x0, y, z], [x1, y, z], BORDER, a, 1, null, 1e9);
  }

  /* ------------------------------------------------------------------ */
  /* Scene 1 — 4:2:0 video slab → PlanarBuf → ConvertPlan ring        */
  /* ------------------------------------------------------------------ */
  // 4K 10-bit 4:2:0 stored as u16: Y 3840*2160*2, Cb/Cr 1920*1080*2 each (all offsets multiples of 64).
  var Y_BYTES = 3840 * 2160 * 2, C_BYTES = 1920 * 1080 * 2, SLAB_BYTES = Y_BYTES + 2 * C_BYTES;
  var F32_FULL = 3840 * 2160 * 12, STRIP_F32 = 3840 * 16 * 12;
  var MiB = 1048576;

  var sceneSlab = {
    id: 'slab', name: '4:2:0 Video Slab', accent: PAL.sky, dur: 15, still: 0.56,
    extent: [12.6, 5.2], center: [0.0, 0.05, 0.6], small: { extent: [11.6, 4.6], center: [0.0, 0.55, 0.6] }, cam: { yaw: -0.32, pitch: 0.3 },
    aria: 'One 64-byte-aligned SharedAlignedSlab is sliced into a Y plane and two half-resolution chroma planes of a PlanarBuf; ConvertPlan streams 16-row strips through a small ring into an RGB canvas instead of allocating a 99.5 MB full-frame RGBF32 buffer; Frame::represent shares the slab.',
    draw: function (R, t) {
      var sy0 = -2.2, sh = 0.32, sz0 = 0.9, sd = 0.9, top = sy0 + sh;
      var aIn = ease(seg(t, 0, 0.08));
      floorGrid(R, sy0 - 0.01, -6, 6.2, -1, 3.6, 0.8, 0.22);
      var segs = [
        { x0: -5.6, x1: -1.6, col: SKY, name: 'Y' },
        { x0: -1.6, x1: -0.6, col: VIOLET, name: 'Cb' },
        { x0: -0.6, x1: 0.4, col: CORAL, name: 'Cr' }
      ];
      var rep = ease(seg(t, 0.84, 0.92));
      var pulseSlab = 0.25 + 0.35 * rep;
      for (var s = 0; s < 3; s++) {
        var g = segs[s];
        R.box(g.x0 + 0.015, sy0, sz0, g.x1 - g.x0 - 0.03, sh, sd, mix(g.col, NIGHT, 0.45), (0.6 + pulseSlab * 0.3) * aIn, { stroke: GOLD, sa: 0.75 * aIn, lw: 1.3 });
      }
      for (var tx = -5.6 + 0.25; tx < 0.4; tx += 0.25)
        R.line([tx, top + 0.002, sz0 + 0.06], [tx, top + 0.002, sz0 + sd - 0.06], GOLD, 0.22 * aIn, 1);
      R.label([-2.6, sy0, sz0], 'SharedAlignedSlab · 1 × ' + (SLAB_BYTES / MiB).toFixed(1) + ' MiB · 64B-aligned', GOLD, { pri: 3, dy: 16, alpha: aIn });

      // Planes lift out of the slab into PlanarBuf cards.
      var lift = ease(seg(t, 0.08, 0.28)), cardA = seg(t, 0.06, 0.12);
      var targets = [
        { x0: -5.6, x1: -1.6, y0: -0.6, y1: 1.4, nx: 16, ny: 8, fn: lumaRGB },
        { x0: -1.2, x1: 0.8, y0: 0.45, y1: 1.45, nx: 8, ny: 4, fn: cbRGB },
        { x0: -1.2, x1: 0.8, y0: -0.65, y1: 0.35, nx: 8, ny: 4, fn: crRGB }
      ];
      var sweep = seg(t, 0.3, 0.82), row = Math.min(7, Math.floor(sweep * 8)), rowF = sweep * 8 - row;
      var sweeping = t >= 0.3 && t < 0.82;
      var cardsC = [];
      for (s = 0; s < 3; s++) {
        var T = targets[s], g2 = segs[s];
        var from = [[g2.x0, top, sz0 + sd], [g2.x1, top, sz0 + sd], [g2.x1, top, sz0], [g2.x0, top, sz0]];
        var to = [[T.x0, T.y1, 0], [T.x1, T.y1, 0], [T.x1, T.y0, 0], [T.x0, T.y0, 0]];
        var C = [v3lerp(from[0], to[0], lift), v3lerp(from[1], to[1], lift), v3lerp(from[2], to[2], lift), v3lerp(from[3], to[3], lift)];
        for (var q = 0; q < 4; q++) C[q][1] += Math.sin(lift * Math.PI) * 0.5;
        cardsC.push(C);
        var cells = frameGrid(T.nx, T.ny), fn = T.fn, activeRow = s === 0 ? row : row >> 1, sNum = s;
        R.card(C, T.nx, T.ny, function (i, j) {
          var c = cells[j * this.nx + i];
          var col = this.fn(c), a = 0.95;
          if (sweeping && j === this.ar) col = mix(col, EMERALD, 0.35);
          return [col, a];
        }.bind({ nx: T.nx, fn: fn, ar: activeRow }), { alpha: cardA, edge: mix(g2.col, BORDER, 0.3), lw: 1.6,
          after: sweeping && lift >= 1 ? (function (ar, ny, sN) {
            return function (at, key) {
              var v0 = ar / ny, v1 = (ar + 1) / ny;
              R.poly([at(-0.01, v0), at(1.01, v0), at(1.01, v1), at(-0.01, v1)], null, 1, { key: key - 0.001, stroke: EMERALD, sa: 0.95, lw: 2 });
            };
          })(activeRow, T.ny, sNum) : null });
        if (lift > 0.02 && lift < 1) {
          R.line([g2.x0, top, sz0], C[3], g2.col, 0.4, 1, [3, 3]);
          R.line([g2.x1, top, sz0], C[2], g2.col, 0.4, 1, [3, 3]);
        }
        if (lift >= 1) R.line([(g2.x0 + g2.x1) / 2, top, sz0 + sd / 2], [(T.x0 + T.x1) / 2, T.y0, 0], g2.col, 0.22 + 0.4 * rep, 1, [2, 4]);
      }
      var offA = seg(t, 0.2, 0.3);
      R.label([-3.6, 1.4, 0], 'Y 3840×2160 u16 · @+0', SKY, { pri: 2, dy: -12, alpha: offA });
      R.label([-0.2, 1.45, 0], 'Cb ½×½ · @+' + fmtInt(Y_BYTES), VIOLET, { pri: 2, m: false, dy: -12, alpha: offA });
      R.label([-0.2, -0.65, 0], 'Cr ½×½ · @+' + fmtInt(Y_BYTES + C_BYTES), CORAL, { pri: 2, m: false, dy: 13, alpha: offA });

      // ConvertPlan + StreamScratch ring.
      var ringA = seg(t, 0.24, 0.32), rc = [2.05, 0.35, 0.15], rr = 0.72, nSlots = 6;
      var spin = sweep * 8 * (Math.PI * 2 / nSlots);
      for (var k = 0; k < nSlots; k++) {
        var ang = -Math.PI / 2 + k * Math.PI * 2 / nSlots - spin;
        var px = rc[0] + Math.cos(ang) * rr, pz = rc[2] + Math.sin(ang) * rr;
        var front = Math.abs(((ang + Math.PI / 2) % (Math.PI * 2) + Math.PI * 2) % (Math.PI * 2));
        var hot = sweeping && (front < 0.5 || front > Math.PI * 2 - 0.5);
        R.box(px - 0.17, rc[1] - 0.17, pz - 0.17, 0.34, 0.34, 0.34, hot ? EMERALD : mix(GOLD, NIGHT, 0.35), (hot ? 0.95 : 0.7) * ringA, { stroke: hot ? WHITE : GOLD, sa: 0.6 * ringA });
        if (hot) R.glow([px, rc[1] + 0.2, pz], 22, EMERALD, 0.5 * ringA);
      }
      var ringPts = [];
      for (k = 0; k <= 40; k++) { var a2 = k / 40 * Math.PI * 2; ringPts.push([rc[0] + Math.cos(a2) * rr, rc[1] - 0.17, rc[2] + Math.sin(a2) * rr]); }
      R.polyline(ringPts, GOLD, 0.3 * ringA, 1);
      R.label([rc[0], rc[1] + 0.55, rc[2]], 'ConvertPlan · StreamScratch', EMERALD, { pri: 2, m: false, dy: -10, alpha: ringA });
      R.label([rc[0], rc[1] - 0.45, rc[2] - rr], '16-row strip ' + (STRIP_F32 / MiB).toFixed(2) + ' MiB', GOLD, { pri: 1, dy: 10, alpha: ringA });

      // RGB output canvas fills strip by strip.
      var cv = [[3.3, 1.05, 0], [5.7, 1.05, 0], [5.7, -0.15, 0], [3.3, -0.15, 0]];
      var rgbCells = frameGrid(16, 8);
      var filled = t >= 0.82 ? 8 : t < 0.3 ? (t < 0.05 ? 8 : 0) : row;
      var fadeOld = t < 0.05 ? 1 - seg(t, 0, 0.05) : 1;
      R.card(cv, 16, 8, function (i, j) {
        var c = rgbCells[j * 16 + i];
        if (j < filled) return [cellRGB255(c), 0.97 * (t < 0.05 ? fadeOld : 1)];
        if (j === row && sweeping) return [cellRGB255(c), 0.97 * ease(rowF)];
        return [PANEL, 0.5];
      }, { alpha: ringA > 0 ? Math.max(ringA, t < 0.05 ? fadeOld : 0) : (t < 0.05 ? fadeOld : 0), edge: mix(EMERALD, BORDER, 0.4), lw: 1.6 });
      R.label([4.5, 1.05, 0], R.small ? 'RGB canvas' : 'RGB canvas · RowPlan sRGB8', EMERALD, { pri: 2, dy: -12, alpha: Math.max(ringA, fadeOld * (t < 0.05 ? 1 : 0)) });

      // Data pulses: strip → ring → canvas row.
      if (sweeping && lift >= 1) {
        var yRowY = 1.4 - (row + 0.5) * 0.25, cRowY = 1.45 - ((row >> 1) + 0.5) * 0.25, crRowY = 0.35 - ((row >> 1) + 0.5) * 0.25;
        var outY = 1.05 - (row + 0.5) * 0.15;
        var ringIn = [rc[0] - rr * 0.2, rc[1], rc[2] - rr], ringOut = [rc[0] + rr * 0.6, rc[1], rc[2] - rr * 0.8];
        for (var pidx = 0; pidx < 3; pidx++) {
          var ph = frac(rowF * 2 + pidx / 3);
          var srcs = [[-1.6, yRowY, 0], [0.8, cRowY, 0], [0.8, crRowY, 0]], cols = [SKY, VIOLET, CORAL];
          var sidx = pidx;
          var p1 = bez(srcs[sidx], [(srcs[sidx][0] + ringIn[0]) / 2, Math.max(srcs[sidx][1], ringIn[1]) + 0.6, -0.4], ringIn, ease(seg(ph, 0, 0.55)));
          if (ph < 0.55) R.glow(p1, 13, cols[sidx], 0.85);
          var ph2 = frac(rowF * 2 + pidx / 3 + 0.5);
          if (ph2 > 0.45) {
            var p2 = bez(ringOut, [(ringOut[0] + 3.3) / 2, outY + 0.5, -0.5], [3.3, outY, 0], ease(seg(ph2, 0.45, 1)));
            R.glow(p2, 14, EMERALD, 0.9);
          }
        }
        R.label([-1.6, yRowY, 0], 'strips(16) · ' + (Math.floor(sweep * 135) + 1) + '/135', EMERALD, { pri: 1, dx: 8, align: 'left', alpha: 1 });
      }

      // Ghost: the 99.5 MB full-frame RGBF32 intermediate that is never allocated.
      var gA = seg(t, 0.3, 0.38) * (1 - seg(t, 0.95, 1));
      if (gA > 0) {
        R.wireBox(2.7, -1.55, 1.6, 3.2, 3.4, 2.4, CORAL, 0.55 * gA, [6, 5]);
        R.line([2.7, -1.55, 1.6], [5.9, 1.85, 1.6], CORAL, 0.35 * gA, 1.2, [3, 4]);
        R.line([5.9, -1.55, 1.6], [2.7, 1.85, 1.6], CORAL, 0.35 * gA, 1.2, [3, 4]);
        R.label([4.3, 1.85, 4.0], '✕ 4K RGBF32 = 99.5 MB · never allocated', CORAL, { pri: 3, dy: -8, alpha: gA });
      }

      // Frame::represent — a second Frame shares the same slab (Arc clone, zero copy).
      if (rep > 0) {
        var tags = [[-4.6, -1.25, 1.75, 'Frame #41'], [-1.0, -1.25, 1.75, 'Frame #42 = represent(#41)']];
        for (var ti = 0; ti < 2; ti++) {
          var tg = tags[ti], tA = ti === 0 ? rep : ease(seg(t, 0.88, 0.95));
          R.box(tg[0] - 0.35, tg[1], tg[2] - 0.2, 0.7, 0.32, 0.4, mix(EMERALD, NIGHT, 0.4), 0.9 * tA, { stroke: EMERALD, sa: tA });
          R.line([tg[0], tg[1], tg[2]], [-2.6, top, sz0 + sd / 2], EMERALD, 0.8 * tA, 1.6, [5, 4]);
          R.label([tg[0], tg[1] + 0.32, tg[2]], tg[3], EMERALD, { pri: 3, dy: -11, alpha: tA });
        }
        var pp = frac(t * 9);
        R.glow(v3lerp([-1.0, -1.25, 1.75], [-2.6, top, sz0 + sd / 2], pp), 12, EMERALD, 0.9 * rep);
        R.glow(v3lerp([-4.6, -1.25, 1.75], [-2.6, top, sz0 + sd / 2], pp), 12, EMERALD, 0.9 * rep);
      }
    },
    hud: function (t) {
      var sweep = seg(t, 0.3, 0.82), strip = t < 0.3 ? 0 : t >= 0.82 ? 135 : Math.floor(sweep * 135) + 1;
      var type = t < 0.08 ? 'BufferPool::checkout_planar_with' : t < 0.3 ? 'PlaneBuf::from_external_with_byte_offset' :
        t < 0.84 ? 'ConvertPlan::convert_signal_into' : 'Frame::represent';
      return [
        ['steady-state allocs', '0 / frame', PAL.emerald],
        ['slab', '1 × ' + (SLAB_BYTES / MiB).toFixed(1) + ' MiB (Y+Cb+Cr, 10-bit)', PAL.gold],
        ['strip ring', (STRIP_F32 / MiB).toFixed(2) + ' MiB < 1 MiB  vs  ' + (F32_FULL / 1e6).toFixed(1) + ' MB 4K F32', PAL.coral],
        ['strip', strip + ' / 135', PAL.sky],
        ['active', type, PAL.violet]
      ];
    },
    caption: function (t) {
      if (t < 0.08) return 'BufferPool leases ONE 64B-aligned SharedAlignedSlab (Arc<PooledSamples>) for the whole 4K 10-bit 4:2:0 frame: 1 allocation, 1 StorageBudget slot, 0 Box::new.';
      if (t < 0.3) return 'PlanarBuf slices the slab at 64B byte_offsets: full-res Y, then half×half Cb and Cr. Each PlaneBuf borrows the same Arc; nothing is copied.';
      if (t < 0.84) return 'ConvertPlan streams (&planar).strips(16): each 16-row Y strip + 8 chroma rows is upsampled into a reusable StreamScratch ring (0.70 MiB, L2-resident) and RowPlan writes the RGB rows. The 99.5 MB full-frame RGBF32 intermediate never exists.';
      return 'Frame::represent (AV1 show_existing_frame) clones the Arc: a second Frame points at the same slab. Zero bytes copied; the slab returns to the pool when the last Frame drops.';
    }
  };

  /* ------------------------------------------------------------------ */
  /* Scene 2 — PixelBuf::new_banded: 16 MiB BandView slabs from a pool    */
  /* ------------------------------------------------------------------ */
  var GW = 32768, GH = 32700, ROWB = GW * 4, RPB = (16 * MiB) / ROWB, NB = Math.ceil(GH / RPB), TAIL = GH - (NB - 1) * RPB;
  var bandSlots = [
    { b: 0, y: 1.6 }, { b: 1, y: 0.88 }, { b: 2, y: 0.16 }, { gap: true, y: -0.56 }, { b: NB - 2, y: -1.28 }, { b: NB - 1, y: -2.0, tail: true }
  ];
  var BX0 = -2.3, BW = 6.6, BH = 0.5, BZ0 = -0.8, BD = 1.6;
  var sweepPlan = [ // [t0, t1, slotIndex]
    [0.20, 0.32, 0], [0.32, 0.44, 1], [0.44, 0.56, 2], [0.56, 0.66, 3], [0.66, 0.77, 4], [0.84, 0.90, 5]
  ];
  function bandRowAt(t) {
    if (t < 0.2) return { row: 0, band: 0, phase: 'lease' };
    for (var i = 0; i < sweepPlan.length; i++) {
      var sp = sweepPlan[i];
      if (t >= sp[0] && t < sp[1]) {
        var u = (t - sp[0]) / (sp[1] - sp[0]), slot = bandSlots[sp[2]], row;
        if (slot.gap) row = 3 * RPB + u * (NB - 5) * RPB;
        else if (slot.tail) row = (NB - 1) * RPB + u * TAIL;
        else row = slot.b * RPB + u * RPB;
        row = Math.min(GH - 1, Math.floor(row));
        return { row: row, band: Math.floor(row / RPB), phase: 'rows', slot: sp[2], u: u };
      }
    }
    if (t < 0.84) return { row: (NB - 1) * RPB - 1, band: NB - 2, phase: 'reconf' };
    return { row: GH - 1, band: NB - 1, phase: 'drop' };
  }
  var sceneBands = {
    id: 'bands', name: '16 MiB Bands', accent: PAL.emerald, dur: 16, still: 0.5,
    extent: [12.0, 5.4], center: [-0.75, -0.05, 0.2], small: { extent: [13.0, 5.0], center: [-0.35, 0.35, 0.2] }, cam: { yaw: -0.42, pitch: 0.34 },
    aria: 'PixelBuf::new_banded splits a 1.07 gigapixel RGBA8 frame into 256 stacked 16 MiB BandView slabs leased from a BufferPool with zero Box::new; a .rows() scanline sweeps across band boundaries and the 60-row tail band reuses capacity via try_reconfigure.',
    draw: function (R, t) {
      floorGrid(R, -2.45, -6.2, 4.6, -1.4, 2.2, 0.8, 0.2);
      // Pool rack.
      var px0 = -5.9, pw = 1.7, shelfY = [1.2, 0.7, 0.2, -0.3, -0.8], pz0 = -0.45, pd = 0.9;
      R.wireBox(px0 - 0.12, -1.15, pz0 - 0.12, pw + 0.24, 2.75, pd + 0.24, GOLD, 0.35, [4, 4]);
      R.label([px0 + pw / 2, 1.6, pz0], 'BufferPool', GOLD, { pri: 3, dy: -10 });
      var info = bandRowAt(t);
      var leased = 0;
      var visible = [0, 1, 2, 4, 5];
      for (var vi = 0; vi < visible.length; vi++) {
        var si = visible[vi], slot = bandSlots[si];
        var lease = ease(seg(t, 0.02 + vi * 0.03, 0.1 + vi * 0.03));
        var ret = ease(seg(t, 0.91 + vi * 0.012, 0.97 + vi * 0.006));
        var out = lease * (1 - ret);
        if (out > 0.5) leased++;
        var tailK = slot.tail ? lerp(1, TAIL / RPB, ease(seg(t, 0.78, 0.84))) * (1 - ret) + ret : 1;
        var full = { x: BX0, y: slot.y, z: BZ0, w: BW, h: BH, d: BD };
        var shelf = { x: px0, y: shelfY[vi], z: pz0, w: pw, h: 0.16, d: pd };
        var x = lerp(shelf.x, full.x, out), w = lerp(shelf.w, full.w, out), d = lerp(shelf.d, full.d, out), z = lerp(shelf.z, full.z, out);
        var h = lerp(shelf.h, full.h * tailK, out);
        var yTop = lerp(shelf.y + shelf.h, full.y + full.h, out) + Math.sin(out * Math.PI) * 0.35;
        var y = yTop - h;
        var active = info.phase === 'rows' && info.slot === si;
        var done = info.phase !== 'lease' && (info.slot > si || (info.phase !== 'rows' && si < 5) || info.phase === 'drop');
        var col = active ? EMERALD : done ? mix(EMERALD, NIGHT, 0.55) : mix(GOLD, NIGHT, 0.4);
        R.box(x, y, z, w, h, d, col, active ? 0.9 : 0.75, { stroke: active ? WHITE : GOLD, sa: active ? 0.8 : 0.5, lw: 1.2 });
        if (out > 0.95) {
          var nl = slot.tail ? 4 : 8;
          for (var li = 1; li < nl; li++) {
            var ly = y + h * li / nl;
            R.line([x + 0.05, ly, z - 0.004], [x + w - 0.05, ly, z - 0.004], WHITE, 0.08, 1);
          }
          var lbl = slot.tail ? (t < 0.78 ? 'band ' + slot.b + ' · tail lease' : 'band ' + slot.b + ' · ' + Math.round(RPB * tailK) + ' rows') :
            R.small ? 'band ' + slot.b + ' · 16 MiB' : 'BandView ' + slot.b + ' · 16 MiB · ' + RPB + ' rows';
          R.label([x + w, y + h / 2, z], lbl, slot.tail ? CORAL : active ? EMERALD : GOLD, { pri: active || slot.tail ? 2 : 1, dx: 8, align: 'left' });
          if (slot.tail && tailK < 0.999) {
            R.wireBox(BX0, slot.y, BZ0, BW, BH, BD, CORAL, 0.6, [4, 4]);
            if (t > 0.78 && t < 0.9) R.label([BX0 + BW / 2, slot.y, BZ0], 'try_reconfigure(w, ' + TAIL + ', Simd64, fmt) · same capacity', CORAL, { pri: 3, dy: 14 });
          }
        }
        if (lease > 0.02 && lease < 0.98) R.glow([x + w / 2, yTop, z + d / 2], 18, GOLD, 0.7);
        if (ret > 0.02 && ret < 0.98) R.glow([x + w / 2, yTop, z + d / 2], 18, GOLD, 0.7);
      }
      // Gap: the 251 bands not drawn.
      var gapY = bandSlots[3].y;
      var gA = seg(t, 0.12, 0.2) * (1 - seg(t, 0.92, 0.98));
      if (gA > 0) {
        R.wireBox(BX0, gapY, BZ0, BW, BH, BD, BORDER, 0.9 * gA, [3, 5]);
        for (var dd = 0; dd < 3; dd++) R.glow([BX0 + BW / 2, gapY + 0.1 + dd * 0.15, BZ0], 6, DIM, 0.8 * gA);
        R.label([BX0 + BW, gapY + BH / 2, BZ0], '⋮ ' + (NB - 5) + ' more 16 MiB bands', DIM, { pri: 1, dx: 8, align: 'left', alpha: gA });
      }
      // .rows() scanline cursor.
      if (info.phase === 'rows') {
        var s2 = bandSlots[info.slot], hh = s2.tail ? BH * TAIL / RPB : BH, yy = s2.y + BH - info.u * hh;
        if (s2.gap) {
          R.line([BX0, yy, BZ0 - 0.01], [BX0 + BW, yy, BZ0 - 0.01], EMERALD, 0.6, 2, [6, 4]);
        } else {
          R.poly([[BX0, s2.y + BH, BZ0 - 0.01], [BX0 + BW, s2.y + BH, BZ0 - 0.01], [BX0 + BW, yy, BZ0 - 0.01], [BX0, yy, BZ0 - 0.01]], EMERALD, 0.22, { flat: true });
          R.line([BX0 - 0.1, yy, BZ0 - 0.012], [BX0 + BW + 0.02, yy, BZ0 - 0.012], WHITE, 0.95, 2.2);
          R.line([BX0 + BW + 0.01, yy, BZ0], [BX0 + BW + 0.01, yy, BZ0 + BD], EMERALD, 0.8, 1.6);
        }
        for (var gi = 0; gi < 7; gi++) R.glow([BX0 + BW * frac(gi / 7 + t * 3), yy, BZ0 - 0.02], 10, EMERALD, 0.65);
        R.label([BX0, yy, BZ0], '.rows() → row ' + fmtInt(info.row), EMERALD, { pri: 3, dx: -10, align: 'right' });
      }
      if (t > 0.9) R.label([BX0 + BW / 2, 2.1, BZ0], 'drop → leases return to pool · 0 frees', GOLD, { pri: 3, dy: -12, alpha: seg(t, 0.9, 0.93) });
    },
    hud: function (t) {
      var info = bandRowAt(t), leased = 0;
      for (var vi = 0; vi < 5; vi++) {
        var out = ease(seg(t, 0.02 + vi * 0.03, 0.1 + vi * 0.03)) * (1 - ease(seg(t, 0.91 + vi * 0.012, 0.97 + vi * 0.006)));
        if (out > 0.5) leased++;
      }
      var leaseN = t < 0.2 ? Math.round(leased / 5 * NB) : t > 0.9 ? Math.round(leased / 5 * NB) : NB;
      return [
        ['frame', GW + '×' + GH + ' RGBA8 · ' + (GW * GH / 1e9).toFixed(2) + ' Gpx · ' + (GW * GH * 4 / (1024 * MiB)).toFixed(2) + ' GiB', PAL.white],
        ['bands', NB + ' × 16 MiB (' + RPB + ' rows) · tail ' + TAIL + ' rows', PAL.gold],
        ['cursor', 'row ' + fmtInt(info.row) + ' → band ' + info.band, PAL.emerald],
        ['pool', 'leased ' + leaseN + ' · Box::new 0', PAL.gold],
        ['active', info.phase === 'lease' ? 'PixelBuf::new_banded' : info.phase === 'rows' ? 'PixelView::rows() / BandView' : info.phase === 'reconf' ? 'try_reconfigure()' : 'Drop → BufferPool', PAL.violet]
      ];
    },
    caption: function (t) {
      if (t < 0.2) return 'PixelBuf::new_banded(32768, 32700, RGBA8) splits the 4 GiB frame into 256 × 16 MiB slabs (128 rows each). Each slab is a 64B-aligned PooledSamples lease from BufferPool: 0 Box::new, 0 B extra struct size.';
      if (t < 0.78) return '.rows() walks the frame as one continuous run of scanlines and steps into the next BandView with a pointer bump, with no per-row division. .bands() exposes the same slabs as BandView<\'a> (as_bytes() + stride_bytes()).';
      if (t < 0.9) return 'Tail: 32700 = 255 × 128 + 60. try_reconfigure(w, 60, Simd64, fmt) reshapes the last lease in place: same capacity, fewer rows, no new allocation.';
      return 'Dropping the PixelBuf hands every 16 MiB lease back to BufferPool. The next frame re-leases the same slabs, so steady state allocates nothing.';
    }
  };

  /* ------------------------------------------------------------------ */
  /* Scene 3 — GainMapView: SDR base + 1/4-res gain map → HDR light-field */
  /* ------------------------------------------------------------------ */
  var GNX = 24, GNY = 12, MNX = 6, MNY = 3, SDR_NITS = 203, ALT_HEADROOM = 2, K_OFF = 1 / 64;
  var gmSamples = (function () {
    var base = frameGrid(GNX, GNY), m = [];
    for (var j = 0; j < MNY; j++) for (var i = 0; i < MNX; i++) {
      var acc = 0, mx = 0;
      for (var b = 0; b < 4; b++) for (var a = 0; a < 4; a++) {
        var c = base[(j * 4 + b) * GNX + i * 4 + a], l = Math.max(c.rgb[0], c.rgb[1], c.rgb[2]);
        acc += l / 16; if (l > mx) mx = l;
      }
      m.push(clamp(Math.pow(clamp((0.45 * acc + 0.55 * mx - 0.3) / 0.68, 0, 1), 1.3), 0, 1));
    }
    var top = Math.max.apply(null, m) || 1;
    return m.map(function (x) { return x / top; });
  })();
  function gmAt(u, v) { // bilinear upsample of the quarter-res map, u,v in [0,1]
    var x = clamp(u * MNX - 0.5, 0, MNX - 1), y = clamp(v * MNY - 0.5, 0, MNY - 1);
    var x0 = Math.floor(x), y0 = Math.floor(y), x1 = Math.min(MNX - 1, x0 + 1), y1 = Math.min(MNY - 1, y0 + 1), fx = x - x0, fy = y - y0;
    var a = gmSamples[y0 * MNX + x0], b = gmSamples[y0 * MNX + x1], c = gmSamples[y1 * MNX + x0], d = gmSamples[y1 * MNX + x1];
    return lerp(lerp(a, b, fx), lerp(c, d, fx), fy);
  }
  function boostOf(t) { return 1 + 3 * t; }
  function gainPeak(W) { // brightest output sample (relative to SDR white) for weight W
    var base = frameGrid(GNX, GNY), pk = 0;
    for (var j = 0; j < GNY; j++) for (var i = 0; i < GNX; i++) {
      var c = base[j * GNX + i], l = Math.max(c.rgb[0], c.rgb[1], c.rgb[2]);
      var o = (l + K_OFF) * Math.pow(2, ALT_HEADROOM * gmAt((i + 0.5) / GNX, (j + 0.5) / GNY) * W) - K_OFF;
      if (o > pk) pk = o;
    }
    return pk;
  }
  function weightOf(boost) { return clamp(Math.log2(boost) / ALT_HEADROOM, 0, 1); }
  var GX0 = -4.8, GX1 = 4.8, GZ0 = -2.4, GZ1 = 2.4, GY = -1.15, ELEV = 1.5;
  function gpos(u, v, y) { return [lerp(GX0, GX1, u), y, lerp(GZ1, GZ0, v)]; }
  var sceneGain = {
    id: 'gainmap', name: 'HDR Gain Map', accent: PAL.violet, dur: 10, still: 0.8, pingpong: true,
    extent: [11.0, 6.4], center: [0, -0.5, -0.45], small: { extent: [10.4, 6.0], center: [0, -0.45, -0.4] }, cam: { yaw: -0.28, pitch: 0.6 },
    aria: 'GainMapView borrows an SDR base image and a quarter-resolution ISO 21496-1 gain map, drawn as an elevation surface; as display boost rises from 1.0x to 4.0x the applied gain lifts highlights into an HDR light-field.',
    draw: function (R, t) {
      var boost = boostOf(t), W = weightOf(boost);
      var base = frameGrid(GNX, GNY);
      // SDR base floor (brightens with applied gain; beams show >SDR-white output).
      var C = [gpos(0, 0, GY), gpos(1, 0, GY), gpos(1, 1, GY), gpos(0, 1, GY)];
      var beams = [];
      R.card(C, GNX, GNY, function (i, j) {
        var c = base[j * GNX + i], G = ALT_HEADROOM * gmAt((i + 0.5) / GNX, (j + 0.5) / GNY);
        var gain = Math.pow(2, G * W), lum = Math.max(c.rgb[0], c.rgb[1], c.rgb[2]);
        var outPeak = (lum + K_OFF) * gain - K_OFF;
        if (outPeak > 1.02) beams.push([i, j, outPeak, c]);
        var lift = 1 + (gain - 1) * 0.22;
        return [mix(scale(cellRGB255(c), lift), WHITE, clamp((gain - 1) * 0.08 * lum, 0, 0.35)), 0.97];
      }, { alpha: 1, edge: mix(VIOLET, BORDER, 0.5), lw: 1.4, gap: 0.04, bias: 2 });
      R.label(gpos(0.5, 1, GY), R.small ? 'SDR base' : 'SDR base · ImageSignalView (Packed | Planar)', SKY, { pri: 3, dy: 16 });

      // Quarter-res gain-map samples as posts (full map height = alt headroom).
      for (var j = 0; j < MNY; j++) for (var i = 0; i < MNX; i++) {
        var m = gmSamples[j * MNX + i], u = (i + 0.5) / MNX, v = (j + 0.5) / MNY;
        var p0 = gpos(u, v, GY + 0.01), pTop = gpos(u, v, GY + 0.12 + m * ELEV);
        R.line(p0, pTop, VIOLET, 0.45, 1.2, [2, 3]);
        R.glow(pTop, 7, VIOLET, 0.7);
      }
      // Applied-gain surface: elevation = G·W stops (rises with boost).
      var SX = 12, SY = 6, hs = [];
      for (var b = 0; b <= SY; b++) for (var a = 0; a <= SX; a++) hs.push(gmAt(a / SX, b / SY));
      for (b = 0; b < SY; b++) for (a = 0; a < SX; a++) {
        var q = [[a, b], [a + 1, b], [a + 1, b + 1], [a, b + 1]], pts = [], hsum = 0;
        for (var k = 0; k < 4; k++) {
          var hv = hs[q[k][1] * (SX + 1) + q[k][0]]; hsum += hv;
          pts.push(gpos(q[k][0] / SX, q[k][1] / SY, GY + 0.12 + hv * ELEV * W));
        }
        var hm = hsum / 4;
        R.poly(pts, mix(VIOLET, GOLD, hm), 0.16 + 0.3 * W * (0.4 + hm), { stroke: mix(VIOLET, WHITE, 0.2), sa: 0.22 + 0.35 * W });
      }
      R.label(gpos(0.08, 0.15, GY + 0.12 + 0.2 * ELEV * W), R.small ? '¼-res gain map' : 'GainMapMetadata · ¼-res map (Proportional)', VIOLET, { pri: 2, dy: -14, lead: true });

      // HDR light-field beams above SDR white.
      beams.sort(function (p, q2) { return q2[2] - p[2]; });
      var peak = 0;
      for (var bi = 0; bi < beams.length && bi < 46; bi++) {
        var bm = beams[bi], bu = (bm[0] + 0.5) / GNX, bv = (bm[1] + 0.5) / GNY, hgt = Math.log2(bm[2]) * 1.1;
        var col = mix(cellRGB255(bm[3]), GOLD, 0.45);
        R.line(gpos(bu, bv, GY + 0.01), gpos(bu, bv, GY + 0.01 + hgt), col, 0.55, 2.2);
        R.glow(gpos(bu, bv, GY + hgt), 9 + 8 * hgt, col, 0.35 + 0.25 * hgt);
        if (bm[2] > peak) peak = bm[2];
      }
      if (beams.length) {
        var top = beams[0];
        R.label(gpos((top[0] + 0.5) / GNX, (top[1] + 0.5) / GNY, GY + Math.log2(top[2]) * 1.1), 'HDR peak ' + Math.round(gainPeak(weightOf(boost)) * SDR_NITS) + ' nits', GOLD, { pri: 3, dy: -16 });
      }
      R.label(gpos(1, 0.05, GY + 1.2), 'GainMapView<\'a> · 0 alloc', VIOLET, { pri: 2, align: 'right' });
    },
    hud: function (t) {
      var boost = boostOf(t), W = weightOf(boost), peak = gainPeak(W);
      return [
        ['display boost', boost.toFixed(2) + '× (' + Math.log2(boost).toFixed(2) + ' stops)', PAL.gold],
        ['weight W', W.toFixed(2) + ' = log2(H)/alt_headroom', PAL.violet],
        ['brightest pixel', Math.round(gainPeak(0) * SDR_NITS) + ' → ' + Math.round(peak * SDR_NITS) + ' nits (SDR white 203)', PAL.coral],
        ['metadata', 'min 0/1 · max 2/1 · γ 1/1 · offsets 1/64 · headroom 0 → 2/1', PAL.sky],
        ['map', '6×3 vs 24×12 base (¼-res) · GainMapView<\'a> 0 alloc', PAL.emerald]
      ];
    },
    caption: function (t) {
      var b = boostOf(t);
      return 'GainMapView<\'a> borrows the SDR base and a ¼-res gain map plus Copy GainMapMetadata (exact ISO 21496-1 rationals). ' +
        'For display headroom H = ' + b.toFixed(2) + '×, W = clamp(log2 H / 2, 0, 1) and each pixel becomes (base + 1/64)·2^(G·W) − 1/64: ' +
        (b < 1.05 ? 'at 1.0× the output is exactly the SDR base.' : b > 3.95 ? 'at 4.0× the full 2-stop map applies (a G = 2 pixel at SDR white 203 nits reaches 812).' : 'the surface and light beams rise as W grows.');
    },
    scrubLabel: function (t) { return 'boost ' + boostOf(t).toFixed(2) + '×'; }
  };

  /* ------------------------------------------------------------------ */
  /* Scene 4 — zero-GAT (&planar).strips(16) lock-free fan-out            */
  /* ------------------------------------------------------------------ */
  var LANES = [
    { name: '1080p', w: 2.2, h: 1.24, cy: 1.35, z: -0.9, col: GOLD, hex: PAL.gold, rate: 2 },
    { name: '720p', w: 1.7, h: 0.96, cy: 0.2, z: -0.25, col: EMERALD, hex: PAL.emerald, rate: 3 },
    { name: '360p', w: 1.1, h: 0.62, cy: -0.85, z: 0.4, col: SKY, hex: PAL.sky, rate: 4 },
    { name: 'UltraHDR poster', w: 1.6, h: 0.9, cy: -1.95, z: 1.05, col: VIOLET, hex: PAL.violet, rate: 1 }
  ];
  var SRC = { x0: -5.8, x1: -2.6, y0: -0.9, y1: 0.9 };
  var sceneFan = {
    id: 'fanout', name: 'Zero-GAT Fan-Out', accent: PAL.coral, dur: 16, still: 0.37,
    extent: [10.8, 5.0], center: [-0.75, -0.2, 0.1], small: { extent: [12.2, 4.6], center: [0.05, 0.25, 0.1] }, cam: { yaw: -0.36, pitch: 0.24 },
    aria: 'One decoded keyframe PlanarBuf is shared by reference; (&planar).strips(16) gives four independent strip cursors that stream lock-free into 1080p, 720p, 360p and UltraHDR poster encoders.',
    draw: function (R, t) {
      floorGrid(R, -2.55, -6.2, 4.4, -1.4, 2.6, 0.8, 0.2);
      var cells = frameGrid(16, 9);
      // Exploded PlanarBuf: Cr, Cb behind the Y plane.
      var ch = frameGrid(8, 5);
      R.card([[-5.0, 1.5, 1.2], [-3.4, 1.5, 1.2], [-3.4, 0.6, 1.2], [-5.0, 0.6, 1.2]], 8, 5, function (i, j) { return [crRGB(ch[j * 8 + i]), 0.9]; }, { edge: mix(CORAL, BORDER, 0.3) });
      R.card([[-5.4, 1.2, 0.6], [-3.8, 1.2, 0.6], [-3.8, 0.3, 0.6], [-5.4, 0.3, 0.6]], 8, 5, function (i, j) { return [cbRGB(ch[j * 8 + i]), 0.9]; }, { edge: mix(VIOLET, BORDER, 0.3) });
      var cursors = [];
      for (var l = 0; l < LANES.length; l++) cursors.push(frac(t * LANES[l].rate + l * 0.13));
      R.card([[SRC.x0, SRC.y1, 0], [SRC.x1, SRC.y1, 0], [SRC.x1, SRC.y0, 0], [SRC.x0, SRC.y0, 0]], 16, 9, function (i, j) {
        return [lumaRGB(cells[j * 16 + i]), 0.95];
      }, { edge: mix(SKY, BORDER, 0.2), lw: 1.8, after: function (at, key) {
        for (var l2 = 0; l2 < LANES.length; l2++) {
          var v = cursors[l2], v1 = Math.min(1, v + 1 / 9);
          R.poly([at(0, v), at(1, v), at(1, v1), at(0, v1)], LANES[l2].col, 0.32, { key: key - 0.001 - l2 * 1e-4, flat: true, stroke: LANES[l2].col, sa: 0.95, lw: 1.6 });
        }
      } });
      R.label([(SRC.x0 + SRC.x1) / 2, SRC.y0, 0], R.small ? '&\'a PlanarBuf keyframe' : '&\'a PlanarBuf · one decoded keyframe', SKY, { pri: 3, dy: 14 });
      R.label([-1.05, 2.05, -0.3], R.small ? 'strips(16) × 4 · 0 Mutex' : '(&planar).strips(16) × 4 · 0 Mutex · 0 GAT', CORAL, { pri: 3 });

      var srcYat = function (v) { return lerp(SRC.y1, SRC.y0, v); };
      for (l = 0; l < LANES.length; l++) {
        var L = LANES[l], p = cursors[l], dx0 = 2.0, dy1 = L.cy + L.h / 2, dy0 = L.cy - L.h / 2;
        var nx = 12, ny = 7, dcells = frameGrid(nx, ny), filled = p * ny;
        var flash = 1 - seg(p, 0, 0.08);
        R.card([[dx0, dy1, L.z], [dx0 + L.w, dy1, L.z], [dx0 + L.w, dy0, L.z], [dx0, dy0, L.z]], nx, ny, function (i, j) {
          var c = dcells[j * this.nx + i], f = this.filled;
          if (j < Math.floor(f)) return [this.hdr ? mix(cellRGB255(c), GOLD, 0.15 * c.Y) : cellRGB255(c), 0.97];
          if (j === Math.floor(f)) return [cellRGB255(c), 0.97 * (f - j)];
          return [PANEL, 0.45];
        }.bind({ nx: nx, filled: filled, hdr: l === 3 }), { edge: mix(L.col, BORDER, 0.25), lw: 1.8 });
        if (flash > 0 && t > 0.02) R.glow([dx0 + L.w / 2, L.cy, L.z], 46, L.col, 0.45 * flash);
        if (l === 3) R.glow([dx0 + L.w * 0.68, dy1 - L.h * 0.43, L.z - 0.05], 22, GOLD, 0.35 + 0.3 * Math.pow(Math.sin(t * 40), 2));
        var stripN = Math.min(135, Math.floor(p * 135) + 1);
        R.label([dx0 + L.w, L.cy, L.z], R.small ? (l === 3 ? 'poster' : L.name) : L.name + ' · ' + stripN + '/135', L.col, { pri: 3, dx: 6, align: 'left' });
        // Path & packets from the lane's own cursor.
        var a0 = [SRC.x1, srcYat(p + 0.5 / 9), 0], b0 = [dx0, lerp(dy1, dy0, Math.min(0.999, p)), L.z];
        var c0 = [(SRC.x1 + dx0) / 2, (a0[1] + b0[1]) / 2 + 0.35 - l * 0.1, L.z * 0.5 - 0.5];
        var path = [];
        for (var s = 0; s <= 16; s++) path.push(bez(a0, c0, b0, s / 16));
        R.polyline(path, L.col, 0.35, 1.4, [4, 4]);
        for (var k = 0; k < 3; k++) {
          var ph = frac(t * L.rate * 9 + k / 3 + l * 0.21);
          R.glow(bez(a0, c0, b0, ease(ph)), 12, L.col, 0.9 * Math.sin(ph * Math.PI));
        }
      }
    },
    hud: function (t) {
      var out = [['shared borrow', '&\'a PlanarBuf: IntoStripSource · 0 Mutex · 0 GAT', PAL.coral]];
      for (var l = 0; l < LANES.length; l++) {
        var p = frac(t * LANES[l].rate + l * 0.13);
        out.push([LANES[l].name, 'strip ' + Math.min(135, Math.floor(p * 135) + 1) + '/135', LANES[l].hex]);
      }
      return out;
    },
    caption: function () {
      return 'One decoded keyframe, borrowed as &\'a PlanarBuf. Because &\'a T: IntoStripSource, each encoder calls (&planar).strips(16) and gets its own cursor over the same planes: four independent read positions, no lock, no copy, no GAT lifetimes. 2160 rows / 16 = 135 strips per rendition.';
    }
  };

  var SCENES = [sceneSlab, sceneBands, sceneGain, sceneFan];

  /* ------------------------------------------------------------------ */
  /* Scoped stylesheet                                                   */
  /* ------------------------------------------------------------------ */
  var CSS = [
    '.zp3d{box-sizing:border-box;width:100%;max-width:100%;min-width:0;background:#0d1020;border:1px solid #2b3260;border-radius:14px;color:#eef0f8;',
    'font:13px/1.45 ui-monospace,SFMono-Regular,Menlo,Consolas,"Liberation Mono",monospace;overflow:hidden;-webkit-tap-highlight-color:transparent}',
    '.zp3d *,.zp3d *::before,.zp3d *::after{box-sizing:border-box}',
    '.zp3d-head{display:flex;flex-wrap:wrap;gap:2px 10px;align-items:baseline;justify-content:space-between;padding:12px 14px 8px}',
    '.zp3d-title{font-weight:700;font-size:14px;letter-spacing:.01em;min-width:0;overflow-wrap:anywhere}',
    '.zp3d-title b{color:#f6c85f;font-weight:700}',
    '.zp3d-sub{color:#8a90b8;font-size:11.5px;min-width:0;overflow-wrap:anywhere}',
    '.zp3d-scenes{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:6px;padding:0 14px 10px}',
    '.zp3d-btn{appearance:none;-webkit-appearance:none;font:inherit;font-size:12px;color:#eef0f8;background:#181d3a;border:1px solid #2b3260;',
    'border-radius:9px;padding:6px 9px;min-height:36px;cursor:pointer;min-width:0;text-align:left;transition:border-color .15s,background .15s}',
    '.zp3d-btn:hover{border-color:#47508e}',
    '.zp3d-btn:focus-visible,.zp3d-range:focus-visible,.zp3d-canvas:focus-visible{outline:2px solid #9ad4ff;outline-offset:2px}',
    '.zp3d-scene{display:flex;gap:7px;align-items:center;overflow:hidden}',
    '.zp3d-scene .n{flex:none;font-size:10.5px;color:var(--acc);border:1px solid var(--acc);border-radius:5px;padding:0 4px;opacity:.85}',
    '.zp3d-scene .l{min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}',
    '.zp3d-scene[aria-pressed="true"]{border-color:var(--acc);background:linear-gradient(180deg,rgba(255,255,255,.06),rgba(255,255,255,0)),#1d2350;box-shadow:inset 0 0 0 1px var(--acc)}',
    '.zp3d-stage{position:relative;width:100%;height:360px;background:radial-gradient(120% 90% at 50% 0%,#1a2048 0%,#0d1020 62%);border-top:1px solid #2b3260;border-bottom:1px solid #2b3260;overflow:hidden}',
    '.zp3d-canvas{display:block;width:100%;height:100%;touch-action:none;cursor:grab;user-select:none;-webkit-user-select:none}',
    '.zp3d-canvas.drag{cursor:grabbing}',
    '.zp3d-hint{position:absolute;right:10px;bottom:8px;font-size:10.5px;color:#8a90b8;pointer-events:none;opacity:.85}',
    '.zp3d-ctrl{display:flex;flex-wrap:wrap;gap:8px 10px;align-items:center;padding:10px 14px 6px}',
    '.zp3d-ctrl .zp3d-btn{flex:none;text-align:center;min-width:84px}',
    '.zp3d-scrub{display:flex;align-items:center;gap:8px;flex:1 1 180px;min-width:0}',
    '.zp3d-range{flex:1 1 auto;min-width:0;width:100%;accent-color:var(--acc,#f6c85f);height:28px;margin:0}',
    '.zp3d-rv{flex:none;font-size:11.5px;color:#c9cde6;min-width:7.5em;text-align:right}',
    '.zp3d-hud{display:flex;flex-wrap:wrap;gap:6px;padding:4px 14px 8px;margin:0;list-style:none}',
    '.zp3d-chip{min-width:0;max-width:100%;font-size:11.5px;line-height:1.35;border:1px solid #2b3260;border-left:3px solid var(--c);border-radius:8px;padding:3px 8px;background:#181d3a;overflow-wrap:anywhere}',
    '.zp3d-chip .k{color:#8a90b8;margin-right:6px}',
    '.zp3d-chip .v{color:#eef0f8}',
    '.zp3d-cap{margin:0;padding:2px 14px 14px;color:#c9cde6;font-size:12px;line-height:1.5;min-height:4.6em;overflow-wrap:anywhere}',
    '.zp3d-sr{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap}',
    '.zp3d.narrow .zp3d-scenes{grid-template-columns:repeat(2,minmax(0,1fr))}',
    '.zp3d.narrow .zp3d-hint{display:none}',
    '.zp3d.narrow .zp3d-head,.zp3d.narrow .zp3d-scenes,.zp3d.narrow .zp3d-ctrl,.zp3d.narrow .zp3d-hud,.zp3d.narrow .zp3d-cap{padding-left:10px;padding-right:10px}',
    '.zp3d.narrow .zp3d-btn{font-size:11.5px;padding:6px 7px}',
    '.zp3d.narrow .zp3d-ctrl .zp3d-btn{min-width:0;flex:1 1 0}',
    '.zp3d.narrow .zp3d-scrub{order:3;flex:1 1 100%}',
    '.zp3d.narrow .zp3d-chip{font-size:11px}'
  ].join('\n');

  function injectStyle() {
    if (document.getElementById('zp-3d-stage-style')) return;
    var st = document.createElement('style');
    st.id = 'zp-3d-stage-style';
    st.textContent = CSS;
    (document.head || document.documentElement).appendChild(st);
  }

  function el(tag, cls, attrs, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (attrs) for (var k in attrs) if (Object.prototype.hasOwnProperty.call(attrs, k)) e.setAttribute(k, attrs[k]);
    if (text !== undefined) e.textContent = text;
    return e;
  }

  /* ------------------------------------------------------------------ */
  /* Mount                                                                */
  /* ------------------------------------------------------------------ */
  function mount(container, opts) {
    if (!container || !container.appendChild) throw new Error('mountZenpixels3DStage: container element required');
    if (container.__zp3dStage) container.__zp3dStage.destroy();
    opts = opts || {};
    injectStyle();

    var mq = window.matchMedia ? window.matchMedia('(prefers-reduced-motion: reduce)') : null;
    var reduced = !!(mq && mq.matches);
    var sceneIdx = 0;
    if (typeof opts.scene === 'number') sceneIdx = clamp(opts.scene | 0, 0, 3);
    else if (typeof opts.scene === 'string') for (var si = 0; si < SCENES.length; si++) if (SCENES[si].id === opts.scene) sceneIdx = si;

    var root = el('section', 'zp3d', { 'aria-label': 'zenpixels 0.6 memory architecture, animated 3D', 'data-zp3d': '' });
    var head = el('div', 'zp3d-head');
    var title = el('div', 'zp3d-title');
    title.innerHTML = '<b>zenpixels 0.6</b> + zencodec-media · pixels in memory';
    head.appendChild(title);
    head.appendChild(el('div', 'zp3d-sub', null, 'drag to orbit · ←/→/↑/↓ on canvas'));
    root.appendChild(head);

    var sceneBar = el('div', 'zp3d-scenes', { role: 'group', 'aria-label': 'Scene' });
    var sceneBtns = SCENES.map(function (s, i) {
      var b = el('button', 'zp3d-btn zp3d-scene', { type: 'button', 'aria-pressed': 'false', 'data-scene': s.id, title: s.name });
      b.style.setProperty('--acc', s.accent);
      b.appendChild(el('span', 'n', { 'aria-hidden': 'true' }, String(i + 1)));
      b.appendChild(el('span', 'l', null, s.name));
      sceneBar.appendChild(b);
      return b;
    });
    root.appendChild(sceneBar);

    var stage = el('div', 'zp3d-stage');
    var canvas = el('canvas', 'zp3d-canvas', { tabindex: '0', role: 'img' });
    stage.appendChild(canvas);
    var hint = el('div', 'zp3d-hint', { 'aria-hidden': 'true' }, 'drag to orbit');
    stage.appendChild(hint);
    root.appendChild(stage);

    var ctrl = el('div', 'zp3d-ctrl');
    var playBtn = el('button', 'zp3d-btn', { type: 'button', 'data-role': 'play' });
    var scrubWrap = el('div', 'zp3d-scrub');
    var range = el('input', 'zp3d-range', { type: 'range', min: '0', max: '1000', step: '1', value: '0', 'aria-label': 'Timeline' });
    var rangeVal = el('span', 'zp3d-rv', { 'aria-hidden': 'true' });
    scrubWrap.appendChild(range); scrubWrap.appendChild(rangeVal);
    var resetBtn = el('button', 'zp3d-btn', { type: 'button', 'data-role': 'reset' }, 'Reset view');
    ctrl.appendChild(playBtn); ctrl.appendChild(scrubWrap); ctrl.appendChild(resetBtn);
    root.appendChild(ctrl);

    var hud = el('ul', 'zp3d-hud', { 'aria-label': 'Live numbers' });
    root.appendChild(hud);
    var cap = el('p', 'zp3d-cap');
    root.appendChild(cap);
    container.appendChild(root);

    var ctx = canvas.getContext('2d');
    var R = new Renderer(ctx);
    var state = {
      t: 0, dir: 1, playing: !reduced && opts.autoplay !== false,
      yaw: 0, pitch: 0, userCam: false, dirty: true, W: 0, H: 0, dpr: 1, visible: true,
      raf: 0, last: 0, clock: 0, hudKey: '', capKey: ''
    };
    var listeners = [];
    function on(target, ev, fn, o) { target.addEventListener(ev, fn, o); listeners.push([target, ev, fn, o]); }

    function scene() { return SCENES[sceneIdx]; }
    function resetCam() { state.yaw = scene().cam.yaw; state.pitch = scene().cam.pitch; state.userCam = false; state.dirty = true; }

    function setScene(i) {
      sceneIdx = clamp(i | 0, 0, SCENES.length - 1);
      var s = scene();
      sceneBtns.forEach(function (b, k) { b.setAttribute('aria-pressed', k === sceneIdx ? 'true' : 'false'); });
      root.style.setProperty('--acc', s.accent);
      range.style.setProperty('--acc', s.accent);
      range.setAttribute('aria-label', s.pingpong ? 'HDR display boost, 1.0× to 4.0×' : 'Timeline');
      canvas.setAttribute('aria-label', s.name + ': ' + s.aria);
      state.t = state.playing ? 0 : s.still;
      state.dir = 1;
      resetCam();
      state.hudKey = ''; state.capKey = '';
      syncRange();
      updateText();
    }
    function syncPlay() {
      playBtn.textContent = state.playing ? '❚❚ Pause' : '▶ Play';
      playBtn.setAttribute('aria-pressed', state.playing ? 'true' : 'false');
      playBtn.setAttribute('aria-label', state.playing ? 'Pause animation' : 'Play animation');
    }
    function syncRange() {
      range.value = String(Math.round(state.t * 1000));
      var s = scene();
      var txt = s.scrubLabel ? s.scrubLabel(state.t) : 't ' + (state.t * s.dur).toFixed(1) + ' / ' + s.dur + ' s';
      rangeVal.textContent = txt;
      range.setAttribute('aria-valuetext', txt);
    }
    function updateText() {
      var s = scene(), rows = s.hud(state.t);
      var key = JSON.stringify(rows);
      if (key !== state.hudKey) {
        state.hudKey = key;
        while (hud.firstChild) hud.removeChild(hud.firstChild);
        rows.forEach(function (r) {
          var li = el('li', 'zp3d-chip');
          li.style.setProperty('--c', r[2]);
          li.appendChild(el('span', 'k', null, r[0]));
          li.appendChild(el('span', 'v', null, r[1]));
          hud.appendChild(li);
        });
      }
      var c = s.caption(state.t);
      if (c !== state.capKey) { state.capKey = c; cap.textContent = c; }
    }

    function resize() {
      var w = Math.max(1, Math.floor(stage.clientWidth || root.clientWidth || 320));
      var narrow = (root.clientWidth || w) < 560;
      root.classList.toggle('narrow', narrow);
      var h = opts.height ? opts.height | 0 : narrow ? 280 : 360;
      stage.style.height = h + 'px';
      var dpr = Math.min(window.devicePixelRatio || 1, 2.5);
      if (w !== state.W || h !== state.H || dpr !== state.dpr) {
        state.W = w; state.H = h; state.dpr = dpr;
        canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
        state.dirty = true;
      }
    }

    function render() {
      var s = scene(), W = state.W, H = state.H;
      ctx.setTransform(state.dpr, 0, 0, state.dpr, 0, 0);
      ctx.clearRect(0, 0, W, H);
      var bg = ctx.createRadialGradient(W * 0.5, -H * 0.2, 10, W * 0.5, H * 0.3, Math.max(W, H));
      bg.addColorStop(0, '#1c2350'); bg.addColorStop(0.55, '#10142b'); bg.addColorStop(1, '#0d1020');
      ctx.fillStyle = bg; ctx.fillRect(0, 0, W, H);
      var sway = (!state.userCam && state.playing && !reduced) ? Math.sin(state.clock * 0.35) * 0.07 : 0;
      R.setup(W, H, { yaw: state.yaw + sway, pitch: state.pitch }, s);
      s.draw(R, state.t);
      R.flush();
      // Scene tag, top-left (crisp 2D overlay).
      ctx.font = '700 ' + (W < 520 ? 10 : 11) + 'px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace';
      ctx.textBaseline = 'top'; ctx.textAlign = 'left';
      ctx.fillStyle = s.accent; ctx.fillText((sceneIdx + 1) + ' / 4  ' + s.name.toUpperCase(), 10, 9);
    }

    function frame(now) {
      state.raf = 0;
      if (!state.visible) return;
      var dt = state.last ? Math.min(0.1, (now - state.last) / 1000) : 0;
      state.last = now;
      if (state.playing) {
        var s = scene();
        state.clock += dt;
        if (s.pingpong) {
          state.t += state.dir * dt / (s.dur / 2);
          if (state.t >= 1) { state.t = 1; state.dir = -1; }
          if (state.t <= 0) { state.t = 0; state.dir = 1; }
        } else state.t = frac(state.t + dt / s.dur);
        state.dirty = true;
        syncRange();
      }
      if (state.dirty) { state.dirty = false; render(); updateText(); }
      state.raf = requestAnimationFrame(frame);
    }
    function kick() { if (!state.raf && state.visible) { state.last = 0; state.raf = requestAnimationFrame(frame); } }

    function setPlaying(p) { state.playing = !!p; syncPlay(); state.dirty = true; kick(); }

    // ---- controls
    sceneBtns.forEach(function (b, i) { on(b, 'click', function () { setScene(i); kick(); }); });
    on(playBtn, 'click', function () { setPlaying(!state.playing); });
    on(resetBtn, 'click', function () { resetCam(); kick(); });
    on(range, 'input', function () { state.t = clamp(+range.value / 1000, 0, 1); state.dirty = true; syncRange(); updateText(); kick(); });

    // ---- orbit (pointer drag inside the canvas only; never leaks to carousels)
    var drag = null;
    function stop(e) { e.stopPropagation(); }
    on(canvas, 'pointerdown', function (e) {
      if (e.button !== undefined && e.button !== 0) return;
      e.stopPropagation();
      drag = { id: e.pointerId, x: e.clientX, y: e.clientY, yaw: state.yaw, pitch: state.pitch };
      try { canvas.setPointerCapture(e.pointerId); } catch (err) { /* ignore */ }
      canvas.classList.add('drag');
    });
    on(canvas, 'pointermove', function (e) {
      if (!drag || e.pointerId !== drag.id) return;
      e.stopPropagation(); e.preventDefault();
      state.yaw = drag.yaw + (e.clientX - drag.x) * 0.0085;
      state.pitch = clamp(drag.pitch + (e.clientY - drag.y) * 0.006, -0.12, 1.25);
      state.userCam = true; state.dirty = true; kick();
    });
    function endDrag(e) {
      if (!drag || (e && e.pointerId !== drag.id)) return;
      if (e) e.stopPropagation();
      drag = null; canvas.classList.remove('drag');
    }
    on(canvas, 'pointerup', endDrag); on(canvas, 'pointercancel', endDrag); on(canvas, 'lostpointercapture', endDrag);
    on(canvas, 'touchstart', stop, { passive: true });
    on(canvas, 'touchmove', stop, { passive: true });
    on(canvas, 'touchend', stop, { passive: true });
    on(canvas, 'mousedown', stop);
    on(canvas, 'keydown', function (e) {
      var k = e.key, d = e.shiftKey ? 0.25 : 0.08;
      if (k === 'ArrowLeft') state.yaw -= d; else if (k === 'ArrowRight') state.yaw += d;
      else if (k === 'ArrowUp') state.pitch = clamp(state.pitch + d, -0.12, 1.25);
      else if (k === 'ArrowDown') state.pitch = clamp(state.pitch - d, -0.12, 1.25);
      else if (k === ' ' || k === 'Enter') setPlaying(!state.playing);
      else return;
      e.preventDefault(); e.stopPropagation();
      state.userCam = true; state.dirty = true; kick();
    });

    // ---- reduced motion, visibility, resize
    if (mq) {
      var onMq = function (e) { reduced = e.matches; if (reduced) setPlaying(false); state.dirty = true; kick(); };
      if (mq.addEventListener) on(mq, 'change', onMq);
    }
    on(document, 'visibilitychange', function () { state.visible = !document.hidden && state.inView !== false; if (state.visible) { state.dirty = true; kick(); } });
    var ro = null, io = null;
    if (window.ResizeObserver) { ro = new ResizeObserver(function () { resize(); kick(); }); ro.observe(root); }
    else on(window, 'resize', function () { resize(); kick(); });
    if (window.IntersectionObserver) {
      io = new IntersectionObserver(function (entries) {
        var e = entries[entries.length - 1];
        state.inView = e.isIntersecting;
        state.visible = e.isIntersecting && !document.hidden;
        if (state.visible) { state.dirty = true; kick(); }
      });
      io.observe(root);
    }

    syncPlay();
    setScene(sceneIdx);
    resize();
    state.dirty = true;
    kick();

    var api = {
      setScene: function (i) {
        if (typeof i === 'string') for (var k = 0; k < SCENES.length; k++) if (SCENES[k].id === i) i = k;
        setScene(i); kick();
      },
      play: function () { setPlaying(true); },
      pause: function () { setPlaying(false); },
      setProgress: function (p) { state.t = clamp(+p || 0, 0, 1); state.dirty = true; syncRange(); updateText(); kick(); },
      resetView: function () { resetCam(); kick(); },
      get scene() { return sceneIdx; },
      get playing() { return state.playing; },
      get progress() { return state.t; },
      destroy: function () {
        if (state.raf) cancelAnimationFrame(state.raf);
        state.raf = 0; state.visible = false;
        listeners.forEach(function (l) { l[0].removeEventListener(l[1], l[2], l[3]); });
        listeners.length = 0;
        if (ro) ro.disconnect();
        if (io) io.disconnect();
        if (root.parentNode) root.parentNode.removeChild(root);
        if (container.__zp3dStage === api) delete container.__zp3dStage;
      }
    };
    container.__zp3dStage = api;
    return api;
  }

  mount.scenes = SCENES.map(function (s) { return s.id; });
  window.mountZenpixels3DStage = mount;
})();
