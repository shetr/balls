// Vertex shader

struct VertexInput {
    @location(0) position: vec2<f32>,
};

struct BallInstance {
    @location(1) position: vec2<f32>,
    @location(2) color: vec3<f32>,
    @location(3) size: f32,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color: vec3<f32>,
};

struct Uniforms {
    width: u32,
    height: u32,
}
@group(0) @binding(0)
var<uniform> uniforms: Uniforms;

@vertex
fn vs_main(
    model: VertexInput,
    instance: BallInstance,
) -> VertexOutput {
    var out: VertexOutput;
    let position = model.position * instance.size + instance.position;
    let normalized_position = position / vec2<f32>(f32(uniforms.width/2), f32(uniforms.height/2));
    out.clip_position = vec4<f32>(normalized_position, 0.0, 1.0);
    out.color = instance.color;
    return out;
}

// Fragment shader

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    return vec4<f32>(in.color, 1.0);
}