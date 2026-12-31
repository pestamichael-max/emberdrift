#version 330
// ===========================================================================
// iterate.vert — ONE fractal-flame IFS step per point.  [TRANSFORM FEEDBACK]
//
// This program has NO fragment shader. The engine runs it with rasterization
// discarded; outputs (out_pos, out_col) are captured straight into a second
// vertex buffer (moderngl `vao.transform`). Ping-ponging two buffers through
// this shader several times per frame is what "computes" the flame.
//
// ⚠ CPU/GPU PARITY CONTRACT (see genome/genome.py header):
//   Variation formulas and numbering below MUST stay byte-for-byte
//   equivalent in meaning to VARIATION_FUNCS in genome/genome.py.
//   Angle convention (flam3 paper):  theta = atan2(x, y)  → GLSL atan(t.x, t.y)
//
// Uniform layout matches genome.pack_uniforms():
//   u_aff_x[i] = (a, b, c)  → tx = a·x + b·y + c
//   u_aff_y[i] = (d, e, f)  → ty = d·x + e·y + f
//   u_cdf[i]   = cumulative selection probability (last entry ≥ 1.0)
//   u_xcol[i]  = palette coordinate this xform drags points toward
//   u_var[i*14 + v] = weight of variation v in xform i
// ===========================================================================

const int MAX_XF  = 6;
const int NUM_VAR = 14;
const float EPS   = 1e-9;
const float PI    = 3.14159265358979;

in  vec2  in_pos;
in  float in_col;
out vec2  out_pos;     // captured by transform feedback
out float out_col;     // captured by transform feedback

uniform int   u_frame;            // global iteration counter → fresh randomness
uniform vec3  u_aff_x[MAX_XF];
uniform vec3  u_aff_y[MAX_XF];
uniform float u_cdf[MAX_XF];
uniform float u_xcol[MAX_XF];
uniform float u_var[MAX_XF * NUM_VAR];

// --------------------------------------------------------------------------
// PCG-style hash RNG. State seeded from (vertex id, frame) so every point
// gets an independent, frame-varying stream. Reference: pcg_hash / O'Neill.
// --------------------------------------------------------------------------
uint pcg(inout uint s) {
    s = s * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}
float rnd(inout uint s) { return float(pcg(s)) * (1.0 / 4294967296.0); }

void main() {
    uint st = (uint(gl_VertexID) * 9781u) ^ (uint(u_frame) * 6271u) ^ 0x9E3779B9u;
    pcg(st);                                  // warm up

    // ---- 1. Pick an xform by its weight CDF ------------------------------
    float u = rnd(st);
    int k = MAX_XF - 1;
    for (int i = 0; i < MAX_XF; i++) {
        if (u <= u_cdf[i]) { k = i; break; }
    }

    // ---- 2. Affine pre-transform ------------------------------------------
    vec2 p = in_pos;
    vec2 t = vec2(dot(u_aff_x[k].xy, p) + u_aff_x[k].z,
                  dot(u_aff_y[k].xy, p) + u_aff_y[k].z);

    // Shared helpers (computed once; several variations reuse them).
    float r2 = dot(t, t);
    float r  = sqrt(r2);
    float th = atan(t.x, t.y);                // flam3 theta = atan2(x, y)

    // ---- 3. Weighted variation blend --------------------------------------
    // Each branch is formula N from the Draves/Reckase flame paper; numbering
    // mirrors VARIATION_NAMES in genome.py. Branches are skipped when weight
    // is zero — typical genomes use 1–3 variations per xform.
    vec2 q = vec2(0.0);
    int base = k * NUM_VAR;
    float w;

    w = u_var[base + 0];   // linear
    if (w > 0.0) q += w * t;

    w = u_var[base + 1];   // sinusoidal
    if (w > 0.0) q += w * vec2(sin(t.x), sin(t.y));

    w = u_var[base + 2];   // spherical
    if (w > 0.0) q += w * (t / (r2 + EPS));

    w = u_var[base + 3];   // swirl
    if (w > 0.0) {
        float sr = sin(r2), cr = cos(r2);
        q += w * vec2(t.x * sr - t.y * cr, t.x * cr + t.y * sr);
    }

    w = u_var[base + 4];   // horseshoe
    if (w > 0.0) {
        float inv = 1.0 / (r + EPS);
        q += w * vec2(inv * (t.x - t.y) * (t.x + t.y), inv * 2.0 * t.x * t.y);
    }

    w = u_var[base + 5];   // polar
    if (w > 0.0) q += w * vec2(th / PI, r - 1.0);

    w = u_var[base + 6];   // handkerchief
    if (w > 0.0) q += w * vec2(r * sin(th + r), r * cos(th - r));

    w = u_var[base + 7];   // heart
    if (w > 0.0) q += w * vec2(r * sin(th * r), -r * cos(th * r));

    w = u_var[base + 8];   // disc
    if (w > 0.0) {
        float kk = th / PI;
        q += w * vec2(kk * sin(PI * r), kk * cos(PI * r));
    }

    w = u_var[base + 9];   // spiral
    if (w > 0.0) {
        float inv = 1.0 / (r + EPS);
        q += w * vec2(inv * (cos(th) + sin(r)), inv * (sin(th) - cos(r)));
    }

    w = u_var[base + 10];  // hyperbolic
    if (w > 0.0) q += w * vec2(sin(th) / (r + EPS), r * cos(th));

    w = u_var[base + 11];  // diamond
    if (w > 0.0) q += w * vec2(sin(th) * cos(r), cos(th) * sin(r));

    w = u_var[base + 12];  // julia (random sheet: omega ∈ {0, π})
    if (w > 0.0) {
        float omega = (rnd(st) < 0.5) ? 0.0 : PI;
        float sq = sqrt(r);
        q += w * vec2(sq * cos(th * 0.5 + omega), sq * sin(th * 0.5 + omega));
    }

    w = u_var[base + 13];  // bubble
    if (w > 0.0) q += w * (t * (4.0 / (r2 + 4.0)));

    // ---- 4. Escape guard ----------------------------------------------------
    // Mirrors cpu_iterate(): non-finite or far-flung points are respawned
    // uniformly in [-1,1]² with a fresh color, keeping every point productive.
    if (any(isnan(q)) || any(isinf(q)) || dot(q, q) > 1.0e10) {
        q = vec2(rnd(st), rnd(st)) * 2.0 - 1.0;
        out_col = rnd(st);
    } else {
        // Color chases the chosen xform's palette coordinate (flame classic).
        out_col = clamp(mix(in_col, u_xcol[k], 0.5), 0.0, 1.0);
    }
    out_pos = q;

    gl_Position = vec4(0.0);   // never rasterized (RASTERIZER_DISCARD)
}
