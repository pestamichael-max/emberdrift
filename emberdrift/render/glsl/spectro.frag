#version 330
// ===========================================================================
// spectro.frag — the polar "evolving spectrograph" ring overlay.
//
// Geometry (all in screen space, aspect-corrected so the ring stays round):
//   angle  → TIME      newest column sits at the write head and the last
//                       ~9 s of spectral history wraps around the circle
//   radius → FREQUENCY log-spaced: inner edge = spectro_fmin (30 Hz),
//                       outer edge = 0.95 × Nyquist (ultrasonics at 96k+)
//   value  → palette-tinted brightness, additively blended over the flame
//
// The ring texture is R32F, width = history columns, height = freq bins;
// render/spectro.py writes one column per frame and passes the head index.
// ===========================================================================

in  vec2 v_uv;
out vec4 f_color;

uniform sampler2D u_ring;       // (history × bins) R32F, AGC-normalized 0..1
uniform sampler2D u_pal;        // shared cosine palette
uniform float u_head;           // write head as fraction of history [0,1)
uniform float u_r0;             // inner radius (1.0 = half screen height)
uniform float u_r1;             // outer radius
uniform float u_gain;           // overlay brightness
uniform float u_aspect;         // width / height

const float TAU = 6.28318530718;

void main() {
    // Centered, aspect-corrected coordinates: y spans [-1, 1].
    vec2 p = (v_uv - 0.5) * 2.0;
    p.x *= u_aspect;

    float r = length(p);
    if (r < u_r0 || r > u_r1) {            // outside the annulus → contribute 0
        f_color = vec4(0.0);
        return;
    }

    float ang = atan(p.y, p.x) / TAU;      // [-0.5, 0.5)
    float hist = fract(u_head - ang);      // newest data at angle 0, ccw aging
    float bin  = (r - u_r0) / (u_r1 - u_r0);

    float v = texture(u_ring, vec2(hist, bin)).r;
    v = v * v;                              // perceptual-ish curve, tames noise

    // Tint by frequency position through the shared palette (offset so the
    // ring reads as related-but-distinct from the flame body).
    vec3 c = texture(u_pal, vec2(bin * 0.7 + 0.15, 0.5)).rgb;

    // Soft edges at the annulus borders.
    float edge = smoothstep(0.0, 0.06, bin) * (1.0 - smoothstep(0.94, 1.0, bin));

    f_color = vec4(c * (v * u_gain * edge), 1.0);   // additive blend (ONE, ONE)
}
