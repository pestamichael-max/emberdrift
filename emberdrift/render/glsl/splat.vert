#version 330
// ===========================================================================
// splat.vert — project IFS points into clip space for additive accumulation.
//
// The "camera" is deliberately minimal: rotation + zoom + aspect correction,
// all driven per-frame by mapping.py (bass→zoom spring, beats→rotation
// kicks). Flame space is roughly [-2, 2]²; zoom ≈ 0.55 frames it nicely.
// Point size is set host-side via ctx.point_size (no gl_PointSize here, so
// GL_PROGRAM_POINT_SIZE state is irrelevant — one less driver quirk).
// ===========================================================================

in  vec2  in_pos;
in  float in_col;

uniform float u_zoom;     // world→clip scale (mapping.py spring output)
uniform float u_rot;      // radians (drift + beat kicks)
uniform float u_aspect;   // render-target width / height

out float v_col;

void main() {
    float c = cos(u_rot), s = sin(u_rot);
    vec2 p = mat2(c, -s, s, c) * in_pos * u_zoom;
    p.x /= u_aspect;                       // keep the flame circular
    gl_Position = vec4(p, 0.0, 1.0);
    v_col = in_col;
}
