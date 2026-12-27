mod egui_tools;

use crate::egui_tools::EguiRenderer;
use std::{iter, sync::Arc};

use cgmath::InnerSpace;
use cgmath::Vector2;
use cgmath::Point3;
use egui_wgpu::wgpu::util::DeviceExt;
use egui_wgpu::{wgpu};
use winit::dpi::PhysicalPosition;
use winit::{
    application::ApplicationHandler,
    event::*,
    event_loop::{ActiveEventLoop, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::Window,
};

use web_time::{Instant};

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;
#[cfg(target_arch = "wasm32")]
use winit::platform::web::EventLoopExtWebSys;

struct Geometry {
    verticies: Vec<[f32; 2]>,
    indicies: Vec<u32>,
}

impl Geometry {
    fn vertex_desc() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<[f32; 2]>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x2,
                },
            ],
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Bounds {
    width_pixels: f32,
    height_pixels: f32,
    world_scale: f32,
}

#[repr(C)]
#[derive(Debug, Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct BoundsRaw {
    width: f32,
    height: f32,
}

impl Bounds {
    fn from_window_size(width: u32, height: u32) -> Bounds {
        Bounds {
            width_pixels: width as f32,
            height_pixels: height as f32,
            world_scale: 50f32,
        }
    }

    fn to_bounds_raw(&self) -> BoundsRaw {
        BoundsRaw { width: self.width(), height: self.height() }
    }

    fn width(&self) -> f32 {
        return self.width_pixels / self.world_scale;
    }

    fn height(&self) -> f32 {
        return self.height_pixels / self.world_scale;
    }

    fn window_to_world(&self, window_x: f64, window_y: f64) -> Vector2<f32> {
        Vector2 { 
            x: (window_x as f32 - self.width_pixels / 2f32) / self.world_scale, 
            y: (self.height_pixels / 2f32 - window_y as f32) / self.world_scale,
        }
    }

    fn left_bound(&self) -> f32 {
        -self.width() / 2f32
    }

    fn right_bound(&self) -> f32 {
        self.width() / 2f32
    }

    fn top_bound(&self) -> f32 {
        self.height() / 2f32
    }

    fn bottom_bound(&self) -> f32 {
        -self.height() / 2f32
    }
}

fn gen_circle_geometry(num_segments: usize) -> Geometry {
    let num_segments = num_segments.max(3);
    let vertex_count = num_segments + 1;
    let index_count = 3 * num_segments;
    let mut verticies: Vec<[f32; 2]> = Vec::with_capacity(vertex_count);
    let mut indicies: Vec<u32> = Vec::with_capacity(index_count);

    let i_center = 0u32;
    verticies.push([0.0, 0.0]);
    for segment in 0..num_segments {
        let t = segment as f32 / num_segments as f32;
        let angle = t * std::f32::consts::TAU;
        verticies.push([angle.cos(), angle.sin()]);

        let i_current = (segment + 1) as u32;
        let i_next = ((segment + 1) % num_segments + 1) as u32;
        indicies.push(i_center);
        indicies.push(i_current);
        indicies.push(i_next);
    }

    Geometry { verticies, indicies }
}

pub struct Ball {
    position: Vector2<f32>,
    position_old: Vector2<f32>,
    velocity: Vector2<f32>,
    acceleration: Vector2<f32>,
    color: Point3<f32>,
    radius: f32,
    density: f32,
}

pub struct Line {
    point: Vector2<f32>,
    dir: Vector2<f32>,
}

impl Line {
    fn mirror(&self, point: Vector2<f32>, scale: f32) -> Vector2<f32> {
        let relative = point - self.point;
        let dir = self.dir.normalize();
        let projected = relative.dot(dir) * dir;
        let rejected = relative - projected;
        return point - (1f32 + scale) * rejected;
    }
}

impl Ball {
    fn new(position: Vector2<f32>, color: Point3<f32>, radius: f32) -> Ball {
        Ball {
            position,
            position_old: position,
            velocity: Vector2::new(0f32, 0f32),
            acceleration: Vector2::new(0f32, 0f32),
            color,
            radius,
            density: 1f32,
        }
    }

    fn area(&self) -> f32 {
        self.radius * std::f32::consts::PI * std::f32::consts::PI
    }

    fn weight(&self) -> f32 {
        self.density * self.area()
    }

    fn to_instance(&self) -> BallInstance {
        BallInstance {
            position: [self.position.x, self.position.y],
            color: [self.color.x, self.color.y, self.color.z],
            size: self.radius,
        }
    }

    fn mirror(&mut self, line: Line, response_coef: f32) {
        let normal = Vector2::new(-line.dir.y, line.dir.x);
        let sign = if normal.dot(self.velocity) > 0.0 { -1f32 } else { 1f32 };
        let normal = normal * sign;

        let normal_velocity = self.velocity.dot(normal) * normal;
        let tangent_velocity = self.velocity - normal_velocity;
        self.velocity = tangent_velocity - response_coef * normal_velocity;

        self.position = line.mirror(self.position, response_coef);
        self.position_old = line.mirror(self.position_old, response_coef);
    }

}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct BallInstance {
    position: [f32; 2],
    color: [f32; 3],
    size: f32,
}

impl BallInstance {
    fn desc() -> wgpu::VertexBufferLayout<'static> {
        use std::mem;
        wgpu::VertexBufferLayout {
            array_stride: mem::size_of::<BallInstance>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x2,
                },
                wgpu::VertexAttribute {
                    offset: mem::size_of::<[f32; 2]>() as wgpu::BufferAddress,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: mem::size_of::<[f32; 5]>() as wgpu::BufferAddress,
                    shader_location: 3,
                    format: wgpu::VertexFormat::Float32,
                },
            ],
        }
    }
}

#[derive(PartialEq, Clone, Copy, Debug)]
pub enum IntegrationType {
    Euler,
    Verlet
}

pub struct State {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    is_surface_configured: bool,
    render_pipeline: wgpu::RenderPipeline,
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    instance_buffer: wgpu::Buffer,
    instance_buffer_capacity: usize,
    bounds_buffer: wgpu::Buffer,
    bounds_bind_group: wgpu::BindGroup,
    num_indices: u32,
    window: Arc<Window>,
    cursor_pos: Option<PhysicalPosition<f64>>,
    scale_factor: f32,
    egui_renderer: EguiRenderer,
    last_frame_time: Instant,
    delta_time: f64,
    avg_delta_time: f64,
    display_delta_time: f64,
    display_delta_time_update: f64,
    balls: Vec<Ball>,
    bounds: Bounds,
    integration_type: IntegrationType,
    use_gravity: bool,
    apply_force: bool,
    response_coef: f32,
}

impl State {
    async fn new(window: Arc<Window>) -> anyhow::Result<State> {
        let size = window.inner_size();

        // The instance is a handle to our GPU
        // BackendBit::PRIMARY => Vulkan + Metal + DX12 + Browser WebGPU
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            flags: Default::default(),
            memory_budget_thresholds: Default::default(),
            backend_options: Default::default(),
            display: None,
        });

        // # Safety
        //
        // The surface needs to live as long as the window that created it.
        // State owns the window so this should be safe.
        let surface = instance.create_surface(window.clone()).unwrap();

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
                apply_limit_buckets: true,
            })
            .await?;

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: None,
                required_features: wgpu::Features::empty(),
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                // WebGL doesn't support all of wgpu's features, so if
                // we're building for the web we'll have to disable some.
                required_limits: if cfg!(target_arch = "wasm32") {
                    wgpu::Limits::downlevel_webgl2_defaults()
                } else {
                    wgpu::Limits::default()
                },
                memory_hints: Default::default(),
                trace: wgpu::Trace::Off, // Trace path
            })
            .await?;

        let surface_caps = surface.get_capabilities(&adapter);
        // Shader code in this tutorial assumes an Srgb surface texture. Using a different
        // one will result all the colors comming out darker. If you want to support non
        // Srgb surfaces, you'll need to account for that when drawing to the frame.
        let surface_format = surface_caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(surface_caps.formats[0]);
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            width: size.width,
            height: size.height,
            present_mode: wgpu::PresentMode::Fifo,
            alpha_mode: surface_caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
            color_space: wgpu::SurfaceColorSpace::Auto,
        };

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });

        let bounds = Bounds::from_window_size(config.width, config.height);

        let bounds_buffer = device.create_buffer_init(
            &wgpu::util::BufferInitDescriptor {
                label: Some("Bounds Buffer"),
                contents: bytemuck::cast_slice(&[bounds.to_bounds_raw()]),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            }
        );

        let bounds_bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }
            ],
            label: Some("bounds_bind_group_layout"),
        });

        let bounds_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            layout: &bounds_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: bounds_buffer.as_entire_binding(),
                }
            ],
            label: Some("bounds_bind_group"),
        });

        let render_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Render Pipeline Layout"),
                bind_group_layouts: &[
                    Some(&bounds_bind_group_layout),
                ],
                immediate_size: 0,
            });

        let render_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Render Pipeline"),
            layout: Some(&render_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[Some(Geometry::vertex_desc()), Some(BallInstance::desc())],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent::REPLACE,
                        alpha: wgpu::BlendComponent::REPLACE,
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                // Setting this to anything other than Fill requires Features::POLYGON_MODE_LINE
                // or Features::POLYGON_MODE_POINT
                polygon_mode: wgpu::PolygonMode::Fill,
                // Requires Features::DEPTH_CLIP_CONTROL
                unclipped_depth: false,
                // Requires Features::CONSERVATIVE_RASTERIZATION
                conservative: false,
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState {
                count: 1,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            // If the pipeline will be used with a multiview render pass, this
            // tells wgpu to render to just specific texture layers.
            multiview_mask: None,
            // Useful for optimizing shader compilation on Android
            cache: None,
        });
        
        let balls: Vec<Ball> = Vec::new();

        let circle_geometry = gen_circle_geometry(30);

        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Vertex Buffer"),
            contents: bytemuck::cast_slice(&circle_geometry.verticies),
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        });
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Index Buffer"),
            contents: bytemuck::cast_slice(&circle_geometry.indicies),
            usage: wgpu::BufferUsages::INDEX,
        });
        let num_indices = circle_geometry.indicies.len() as u32;

        let egui_renderer = EguiRenderer::new(&device, config.format, None, 1, &window);

        let scale_factor = 1.0;

        let instance_data = balls.iter().map(Ball::to_instance).collect::<Vec<_>>();
        let instance_buffer_capacity = 1000usize;
        let instance_buffer_size = (instance_buffer_capacity * std::mem::size_of::<BallInstance>()) as u64;

        let instance_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Instance Buffer"),
            size: instance_buffer_size,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&instance_buffer, 0, bytemuck::cast_slice(&instance_data));

        Ok(Self {
            surface,
            device,
            queue,
            config,
            is_surface_configured: false,
            render_pipeline,
            vertex_buffer,
            index_buffer,
            instance_buffer,
            instance_buffer_capacity,
            bounds_buffer,
            bounds_bind_group,
            num_indices,
            window,
            cursor_pos: None,
            egui_renderer,
            scale_factor,
            last_frame_time: Instant::now(),
            delta_time: 1f64 / 60f64,
            avg_delta_time: 1f64 / 60f64,
            display_delta_time: 1f64 / 60f64,
            display_delta_time_update: 0f64,
            balls,
            bounds,
            integration_type: IntegrationType::Verlet,
            use_gravity: true,
            apply_force: false,
            response_coef: 0.75f32,
        })
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width > 0 && height > 0 {
            self.config.width = width;
            self.config.height = height;
            self.surface.configure(&self.device, &self.config);
            self.is_surface_configured = true;
            self.bounds = Bounds::from_window_size(width, height);
        }
    }

    fn update(&mut self) {
        let delta_time = self.delta_time as f32;

        if self.use_gravity {
            let gravity = Vector2::new(0f32, -10f32);

            for ball in &mut self.balls {
                ball.acceleration += gravity;
            }
        }

        if self.apply_force && let Some(cursor_pos) = self.cursor_pos {
            let force_size = 20f32;

            let force_pos = self.bounds.window_to_world(cursor_pos.x, cursor_pos.y);
            for ball in &mut self.balls {
                ball.acceleration += force_size * (force_pos - ball.position).normalize();
            }
        }

        for ball in &mut self.balls {
            match self.integration_type {
                IntegrationType::Euler => {
                    ball.velocity += ball.acceleration * delta_time;
                    ball.position_old = ball.position;
                    ball.position += ball.velocity * delta_time;
                },
                IntegrationType::Verlet => {
                    let displacement = ball.position - ball.position_old;
                    ball.velocity = displacement / delta_time;
                    ball.position_old = ball.position;
                    ball.position += displacement + ball.acceleration * delta_time * delta_time;
                },
            }
            ball.acceleration = Vector2::new(0f32, 0f32);
        }

        for i in 0..self.balls.len() {
            for j in 0..i {
                let v = self.balls[i].position - self.balls[j].position;
                let center_distance = v.magnitude();
                let min_distance = self.balls[i].radius + self.balls[j].radius;
                let distance = center_distance - min_distance;
                if distance < 0f32 {
                    let n = v / center_distance;
                    let weight_sum = self.balls[i].weight() + self.balls[j].weight();

                    match self.integration_type {
                        IntegrationType::Euler => {
                            //self.balls[i].velocity = (self.balls[i].velocity * self.balls[i].weight()) / weight_sum;

                        },
                        IntegrationType::Verlet => {
                            let mass_ratio_i = self.balls[i].weight() / weight_sum;
                            let mass_ratio_j = self.balls[j].weight() / weight_sum;
                            let delta = 0.5f32 * self.response_coef * distance;

                            self.balls[i].position -= n * (mass_ratio_j * delta);
                            self.balls[j].position += n * (mass_ratio_i * delta);

                            self.balls[i].velocity = (self.balls[i].position - self.balls[i].position_old) / delta_time;
                            self.balls[j].velocity = (self.balls[j].position - self.balls[j].position_old) / delta_time;
                        },
                    }
                }
            }
        }

        for ball in &mut self.balls {
            if ball.position.y - ball.radius < self.bounds.bottom_bound() {
                ball.mirror(Line { point: Vector2::new(0f32, self.bounds.bottom_bound() + ball.radius), dir: Vector2::new(1f32, 0f32) }, self.response_coef);
            }
            if ball.position.y + ball.radius > self.bounds.top_bound() {
                ball.mirror(Line { point: Vector2::new(0f32, self.bounds.top_bound() - ball.radius), dir: Vector2::new(1f32, 0f32) }, self.response_coef);
            }
            if ball.position.x - ball.radius < self.bounds.left_bound() {
                ball.mirror(Line { point: Vector2::new(self.bounds.left_bound() + ball.radius, 0f32), dir: Vector2::new(0f32, 1f32) }, self.response_coef);
            }
            if ball.position.x + ball.radius > self.bounds.right_bound() {
                ball.mirror(Line { point: Vector2::new(self.bounds.right_bound() - ball.radius, 0f32), dir: Vector2::new(0f32, 1f32) }, self.response_coef);
            }
        }

        let instance_data = self.balls.iter().map(Ball::to_instance).collect::<Vec<_>>();
        self.queue.write_buffer(&self.instance_buffer, 0, bytemuck::cast_slice(&instance_data));
        self.queue.write_buffer(&self.bounds_buffer, 0, bytemuck::cast_slice(&[self.bounds.to_bounds_raw()]));
    }

    fn handle_mouse(&mut self, _event_loop: &ActiveEventLoop, button: MouseButton, state: ElementState) {
        if let Some(pos) = self.cursor_pos {
            match (button, state.is_pressed()) {
                (MouseButton::Left, true) => {
                    self.balls.push(Ball::new(
                        self.bounds.window_to_world(pos.x, pos.y),
                        Point3::new(1f32, 1f32, 1f32),
                        0.2f32
                    ));
                }
                (MouseButton::Left, false) => {}
                (MouseButton::Right, true) => {
                    self.apply_force = true;
                }
                (MouseButton::Right, false) => {
                    self.apply_force = false;
                }
                _ => {}
            }
        }
    }

    fn handle_key(&mut self, event_loop: &ActiveEventLoop, key: KeyCode, pressed: bool) {
        match (key, pressed) {
            (KeyCode::Escape, true) => event_loop.exit(),
            _ => {}
        }
    }

    fn render(&mut self) -> anyhow::Result<()> {
        self.window.request_redraw();

        // We can't render unless the surface is configured
        if !self.is_surface_configured {
            return Ok(());
        }

        let output = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(surface_texture) => surface_texture,
            wgpu::CurrentSurfaceTexture::Suboptimal(surface_texture) => {
                surface_texture
            }
            wgpu::CurrentSurfaceTexture::Timeout
            | wgpu::CurrentSurfaceTexture::Occluded
            | wgpu::CurrentSurfaceTexture::Validation => {
                // Skip this frame
                return Ok(());
            }
            wgpu::CurrentSurfaceTexture::Outdated => {
                self.surface.configure(&self.device, &self.config);
                return Ok(());
            }
            wgpu::CurrentSurfaceTexture::Lost => {
                // You could recreate the devices and all resources
                // created with it here, but we'll just bail
                anyhow::bail!("Lost device");
            }
        };
        let view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Render Encoder"),
            });

        {
            let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Render Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.0,
                            g: 0.0,
                            b: 0.0,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
                multiview_mask: None,
            });

            render_pass.set_pipeline(&self.render_pipeline);
            render_pass.set_bind_group(0, &self.bounds_bind_group, &[]);
            render_pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
            render_pass.set_vertex_buffer(1, self.instance_buffer.slice(..));
            render_pass.set_index_buffer(self.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            render_pass.draw_indexed(0..self.num_indices, 0, 0..self.balls.len() as _);
        }

        let screen_descriptor = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [self.config.width, self.config.height],
            pixels_per_point: self.window.scale_factor() as f32
                * self.scale_factor,
        };

        {
            self.egui_renderer.begin_frame(&self.window);

            egui::Window::new("Settings")
                .resizable(true)
                .vscroll(true)
                .default_open(false)
                .show(self.egui_renderer.context(), |ui| {

                    let _ = ui.checkbox(&mut self.use_gravity, "Use Gravity");

                    let _ = ui.add(egui::Slider::new(&mut self.response_coef, 0.0..=1.0).text("Response Coef."));
                    
                    egui::ComboBox::from_label("Integration Type")
                    .selected_text(format!("{:?}", self.integration_type))
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut self.integration_type, IntegrationType::Euler, "Euler");
                        ui.selectable_value(&mut self.integration_type, IntegrationType::Verlet, "Verlet");
                    });
                    
                    ui.separator();

                    ui.label(format!("Frame time: {:.0} ms", self.display_delta_time * 1000f64));
                    ui.label(format!("FPS: {:.0}", 1f64 / self.display_delta_time));

                    ui.separator();
                    ui.horizontal(|ui| {
                        ui.label(format!(
                            "Pixels per point: {}",
                            self.egui_renderer.context().pixels_per_point()
                        ));
                        if ui.button("-").clicked() {
                            self.scale_factor = (self.scale_factor - 0.1).max(0.3);
                        }
                        if ui.button("+").clicked() {
                            self.scale_factor = (self.scale_factor + 0.1).min(3.0);
                        }
                    });
                });

            self.egui_renderer.end_frame_and_draw(
                &self.device,
                &self.queue,
                &mut encoder,
                &self.window,
                &view,
                screen_descriptor,
            );
        }

        self.queue.submit(iter::once(encoder.finish()));
        self.queue.present(output);

        Ok(())
    }
}

pub struct App {
    #[cfg(target_arch = "wasm32")]
    proxy: Option<winit::event_loop::EventLoopProxy<State>>,
    state: Option<State>,
}

impl App {
    pub fn new(#[cfg(target_arch = "wasm32")] event_loop: &EventLoop<State>) -> Self {
        #[cfg(target_arch = "wasm32")]
        let proxy = Some(event_loop.create_proxy());
        Self {
            state: None,
            #[cfg(target_arch = "wasm32")]
            proxy,
        }
    }
}

impl ApplicationHandler<State> for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        #[allow(unused_mut)]
        let mut window_attributes = Window::default_attributes();

        #[cfg(target_arch = "wasm32")]
        {
            use wasm_bindgen::JsCast;
            use winit::platform::web::WindowAttributesExtWebSys;

            const CANVAS_ID: &str = "canvas";

            let window = wgpu::web_sys::window().unwrap_throw();
            let document = window.document().unwrap_throw();
            let canvas = document.get_element_by_id(CANVAS_ID).unwrap_throw();
            let html_canvas_element = canvas.unchecked_into();
            window_attributes = window_attributes.with_canvas(Some(html_canvas_element));
        }

        let window = Arc::new(event_loop.create_window(window_attributes).unwrap());

        #[cfg(not(target_arch = "wasm32"))]
        {
            // If we are not on web we can use pollster to
            // await the
            self.state = Some(pollster::block_on(State::new(window)).unwrap());
        }

        #[cfg(target_arch = "wasm32")]
        {
            if let Some(proxy) = self.proxy.take() {
                wasm_bindgen_futures::spawn_local(async move {
                    assert!(proxy
                        .send_event(
                            State::new(window)
                                .await
                                .expect("Unable to create canvas!!!")
                        )
                        .is_ok())
                });
            }
        }
    }

    #[allow(unused_mut)]
    fn user_event(&mut self, _event_loop: &ActiveEventLoop, mut event: State) {
        #[cfg(target_arch = "wasm32")]
        {
            event.window.request_redraw();
            event.resize(
                event.window.inner_size().width,
                event.window.inner_size().height,
            );
        }
        self.state = Some(event);
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: winit::window::WindowId,
        event: WindowEvent,
    ) {
        let app_state = match &mut self.state {
            Some(canvas) => canvas,
            None => return,
        };

        // let egui render to process the event first
        let egui_response = app_state.egui_renderer.handle_input(&app_state.window, &event);
        let egui_context = app_state.egui_renderer.context();

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => app_state.resize(size.width, size.height),
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let prev_delta_time = app_state.delta_time;
                app_state.delta_time = (now - app_state.last_frame_time).as_secs_f64();
                app_state.avg_delta_time = (app_state.avg_delta_time + prev_delta_time + app_state.delta_time) / 3f64;
                app_state.last_frame_time = now;

                app_state.display_delta_time_update += app_state.delta_time;
                if app_state.display_delta_time_update > 0.5f64 {
                    app_state.display_delta_time = app_state.avg_delta_time;
                    app_state.display_delta_time_update -= 0.5f64;
                }

                app_state.update();
                match app_state.render() {
                    Ok(_) => {}
                    Err(e) => {
                        // Log the error and exit gracefully
                        log::error!("{e}");
                        event_loop.exit();
                    }
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                app_state.cursor_pos = Some(position);
            }
            WindowEvent::MouseInput { state, button, .. } => {
                // Work around egui 0.38 `is_pointer_over_egui()` / `egui_response.consumed`
                // returning `true` over `Order::Background` when using `begin_pass`/`end_pass`.
                let over_egui_window = app_state
                    .cursor_pos
                    .map(|pos| {
                        let ppp = egui_context.pixels_per_point();
                        let egui_pos = egui::pos2(pos.x as f32 / ppp, pos.y as f32 / ppp);
                        egui_context
                            .layer_id_at(egui_pos)
                            .is_some_and(|layer| layer.order != egui::Order::Background)
                    })
                    .unwrap_or(false);

                let egui_owns_click = over_egui_window || egui_context.egui_is_using_pointer();

                if !egui_owns_click {
                    app_state.handle_mouse(event_loop, button, state);
                }
            },
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(code),
                        state: key_state,
                        ..
                    },
                ..
            } => {
                if egui_response.consumed || egui_context.egui_wants_keyboard_input() {
                    return;
                }
                app_state.handle_key(event_loop, code, key_state.is_pressed());
            } 
            _ => {}
        }
    }
}

pub fn run() -> anyhow::Result<()> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        env_logger::init();
    }
    #[cfg(target_arch = "wasm32")]
    {
        console_log::init_with_level(log::Level::Info).unwrap_throw();
    }

    let event_loop = EventLoop::with_user_event().build()?;
    #[cfg(not(target_arch = "wasm32"))]
    {
        let mut app = App::new();
        event_loop.run_app(&mut app)?;
    }
    #[cfg(target_arch = "wasm32")]
    {
        let app = App::new(&event_loop);
        event_loop.spawn_app(app);
    }

    Ok(())
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(start)]
pub fn run_web() -> Result<(), wasm_bindgen::JsValue> {
    console_error_panic_hook::set_once();
    run().unwrap_throw();

    Ok(())
}