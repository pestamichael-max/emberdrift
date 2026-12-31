#version 330
// ===========================================================================
// tonemap.frag — accumulation buffer → screen. The flame "developer bath".
//
// Flame images live in the density domain: a pixel hit 10 000× must not be
// 10 000× brighter than one hit once. The classic answer is log mapping:
//     mean_color = rgb / density           (recovers hue)
//     brightness = log(1 + density·E)      (compresses dynamic range)
// Then saturation shaping, a gentle vignette (projector edges), gamma, and
// a ±0.5 LSB hash dither to kill gradient banding on 8-bit outputs.
// ===========================================================================

in  vec2 v_uv;
out vec4 f_color;

uniform sampler2D u_acc;        // RGBA16F accumulation (rgb=Σcolor, a=Σhits)
uniform float u_exposure;       // mapping.py: loudness swells this
uniform float u_gamma;
uniform float u_sat;            // 0 = grayscale, 1 = native, >1 = vivid
uniform float u_vig;            // vignette strength
uniform float u_time;           // animates the dither pattern

float hash12(vec2 p) {
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}

void main() {
    vec4 acc = texture(u_acc, v_uv);
    float d = acc.a;

    vec3 col = (d > 1e-6) ? acc.rgb / d : vec3(0.0);   // mean palette color
    col *= log(1.0 + d * u_exposure);                  // log-density brightness

    float luma = dot(col, vec3(0.2126, 0.7152, 0.0722));
    col = mix(vec3(luma), col, u_sat);                 // saturation shaping

    vec2 q = v_uv - 0.5;
    col *= 1.0 - u_vig * dot(q, q) * 2.0;              // soft vignette

    col = pow(max(col, 0.0), vec3(1.0 / u_gamma));     // display gamma
    col += (hash12(v_uv + fract(u_time)) - 0.5) * (1.0 / 255.0);  // dither

    f_color = vec4(col, 1.0);
}
