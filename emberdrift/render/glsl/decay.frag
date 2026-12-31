#version 330
// ===========================================================================
// decay.frag — multiplicative fade of the accumulation buffer (the TRAILS).
//
// Instead of clearing the accumulator every frame, we multiply it by a
// decay factor (≈0.94, sub-bass pushes it toward 0.985 via mapping.py).
// Implemented as an in-place blend trick — no ping-pong FBO required:
//     blend_func = (ZERO, SRC_COLOR, ZERO, SRC_ALPHA)
//     ⇒ dst = dst × fragment_output      (component-wise)
// Blending legally reads the destination, so writing the same FBO is fine.
// This persistence is also what makes genome evolution look continuous:
// old structure literally fades under the new.
// ===========================================================================

uniform float u_decay;     // per-frame retention, e.g. 0.94
out vec4 f_color;

void main() {
    f_color = vec4(u_decay);     // multiplies RGB and density alike
}
