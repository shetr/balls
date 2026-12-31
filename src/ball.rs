
use cgmath::InnerSpace;
use cgmath::{Point3, Vector2};
use egui_wgpu::wgpu;

pub struct Ball {
    pub position: Vector2<f32>,
    pub position_old: Vector2<f32>,
    pub velocity: Vector2<f32>,
    pub acceleration: Vector2<f32>,
    pub color: Point3<f32>,
    pub radius: f32,
    pub density: f32,
}

pub struct Line {
    pub point: Vector2<f32>,
    pub dir: Vector2<f32>,
}

impl Line {
    pub fn mirror(&self, point: Vector2<f32>, scale: f32) -> Vector2<f32> {
        let relative = point - self.point;
        let dir = self.dir.normalize();
        let projected = relative.dot(dir) * dir;
        let rejected = relative - projected;
        return point - (1f32 + scale) * rejected;
    }
}

impl Ball {
    pub fn new(position: Vector2<f32>, color: Point3<f32>, radius: f32) -> Ball {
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

    pub fn area(&self) -> f32 {
        self.radius * std::f32::consts::PI * std::f32::consts::PI
    }

    pub fn weight(&self) -> f32 {
        self.density * self.area()
    }

    pub fn to_instance(&self) -> BallInstance {
        BallInstance {
            position: [self.position.x, self.position.y],
            color: [self.color.x, self.color.y, self.color.z],
            size: self.radius,
        }
    }

    pub fn mirror(&mut self, line: Line, response_coef: f32) {
        let normal = Vector2::new(-line.dir.y, line.dir.x);
        let sign = if normal.dot(self.velocity) > 0.0 { -1f32 } else { 1f32 };
        let normal = normal * sign;

        let normal_velocity = self.velocity.dot(normal) * normal;
        let tangent_velocity = self.velocity - normal_velocity;
        self.velocity = tangent_velocity - response_coef * normal_velocity;

        self.position = line.mirror(self.position, response_coef);
        self.position_old = line.mirror(self.position_old, response_coef);
    }

    pub fn collides(&self, other: &Ball) -> bool {
        let v = self.position - other.position;
        let center_distance = v.magnitude();
        let min_distance = self.radius + other.radius;
        let distance = center_distance - min_distance;
        return distance < 0f32;
    }

}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct BallInstance {
    position: [f32; 2],
    color: [f32; 3],
    size: f32,
}

impl BallInstance {
    pub fn desc() -> wgpu::VertexBufferLayout<'static> {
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