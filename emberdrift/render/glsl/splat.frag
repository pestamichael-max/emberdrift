#version 330
// ===========================================================================
// splat.frag — write one point's contribution into the accumulation buffer.
//
// Blending is (ONE, ONE): RGB accumulates palette color, ALPHA accumulates
// hit COUNT (density). tonemap.frag later divides rgb/alpha to recover the
// mean color and log-maps the density — the classic flame "log-density"
// look, restructured for real-time GPU accumulation.
// ===========================================================================

in  float v_col;                 // palette coordinate carried by the point
out vec4  f_color;

uniform sampler2D u_pal;         // 256×1 cosine palette strip
uniform float     u_gain;        // loudness-driven splat energy (mapping.py)

void main() {
    vec3 c = texture(u_pal, vec2(v_col, 0.5)).rgb;
    f_color = vec4(c * u_gain, 1.0);     // .a = +1 density per hit
}
