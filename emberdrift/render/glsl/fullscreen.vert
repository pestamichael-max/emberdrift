#version 330
// ===========================================================================
// fullscreen.vert — bufferless fullscreen pass (decay / tonemap / spectro).
//
// Classic single-triangle trick: 3 vertices generated from gl_VertexID
// cover the whole screen (the triangle overshoots; clipping trims it).
// No VBO needed → moderngl `ctx.vertex_array(prog, [])`, render(vertices=3).
// v_uv spans [0,1] over the visible region.
// ===========================================================================

out vec2 v_uv;

void main() {
    vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    v_uv = p;
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
