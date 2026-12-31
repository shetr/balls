use std::time::Instant;

use cgmath::{InnerSpace, MetricSpace, Point3};
use cgmath::{Vector2};
use winit::dpi::PhysicalPosition;

use crate::ball::{Ball, Line};


#[derive(PartialEq, Clone, Copy, Debug)]
pub enum IntegrationType {
    Euler,
    Verlet
}

pub struct PhysicsSettings {
    pub integration_type: IntegrationType,
    pub down_gravity: bool,
    pub ball_gravity: bool,
    pub ball_collisions: bool,
    pub apply_mouse_force: bool,
    pub mouse_force_size: f32,
    pub response_coef: f32,
}

pub struct FrameTime {
    pub last_frame_time: Instant,
    pub delta_time: f64,
    pub avg_delta_time: f64,
    pub display_delta_time: f64,
    pub display_delta_time_update: f64,
}

impl FrameTime {
    pub fn update(&mut self) {
        let now = Instant::now();
            let prev_delta_time = self.delta_time;
            self.delta_time = (now - self.last_frame_time).as_secs_f64();
            self.avg_delta_time = (self.avg_delta_time + prev_delta_time + self.delta_time) / 3f64;
            self.last_frame_time = now;

            self.display_delta_time_update += self.delta_time;
            if self.display_delta_time_update > 0.5f64 {
                self.display_delta_time = self.avg_delta_time;
                self.display_delta_time_update -= 0.5f64;
            }
    }
}


#[repr(C)]
#[derive(Debug, Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Bounds {
    pub width_pixels: f32,
    pub height_pixels: f32,
    pub world_scale: f32,
}


#[repr(C)]
#[derive(Debug, Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct BoundsRaw {
    pub width: f32,
    pub height: f32,
}

impl Bounds {
    pub fn from_window_size(width: u32, height: u32) -> Bounds {
        Bounds {
            width_pixels: width as f32,
            height_pixels: height as f32,
            world_scale: 50f32,
        }
    }

    pub fn to_bounds_raw(&self) -> BoundsRaw {
        BoundsRaw { width: self.width(), height: self.height() }
    }

    pub fn width(&self) -> f32 {
        return self.width_pixels / self.world_scale;
    }

    pub fn height(&self) -> f32 {
        return self.height_pixels / self.world_scale;
    }

    pub fn window_to_world(&self, window_x: f64, window_y: f64) -> Vector2<f32> {
        Vector2 { 
            x: (window_x as f32 - self.width_pixels / 2f32) / self.world_scale, 
            y: (self.height_pixels / 2f32 - window_y as f32) / self.world_scale,
        }
    }

    pub fn left_bound(&self) -> f32 {
        -self.width() / 2f32
    }

    pub fn right_bound(&self) -> f32 {
        self.width() / 2f32
    }

    pub fn top_bound(&self) -> f32 {
        self.height() / 2f32
    }

    pub fn bottom_bound(&self) -> f32 {
        -self.height() / 2f32
    }
}



pub struct Simulation {
    pub balls: Vec<Ball>,
    pub bounds: Bounds,
    pub physics_settings: PhysicsSettings,
    pub frame_time: FrameTime,
    pub cursor_pos: Option<PhysicalPosition<f64>>,
    pub create_balls: bool,
    pub iterations_per_frame: u32,
}

impl Simulation {

    pub fn new(width: u32, height: u32) -> Self {
        Simulation { 
            balls: Vec::new(),
            bounds: Bounds::from_window_size(width, height),
            physics_settings: PhysicsSettings {
                integration_type: IntegrationType::Verlet,
                down_gravity: true,
                ball_gravity: false,
                ball_collisions: true,
                apply_mouse_force: false,
                mouse_force_size: 20f32,
                response_coef: 0.75f32,
            },
            frame_time: FrameTime {
                last_frame_time: Instant::now(),
                delta_time: 1f64 / 60f64,
                avg_delta_time: 1f64 / 60f64,
                display_delta_time: 1f64 / 60f64,
                display_delta_time_update: 0f64,
            },
            cursor_pos: None,
            create_balls: false,
            iterations_per_frame: 5,
        }
    }

    pub fn delta_time(&self) -> f32 {
        self.frame_time.delta_time as f32 / self.iterations_per_frame as f32
    }

    pub fn update(&mut self) {
        if self.create_balls {
            self.create_ball();
        }

        for _ in 0..self.iterations_per_frame {
            self.update_acceleration();
            self.integrate();
            if self.physics_settings.ball_collisions {
                self.resolve_ball_collisions();
            }
            self.resolve_wall_collisions();
        }
    }

    fn create_ball(&mut self) {
        if let Some(pos) = self.cursor_pos {

            let new_ball = Ball::new(
                self.bounds.window_to_world(pos.x, pos.y),
                Point3::new(1f32, 1f32, 1f32),
                0.2f32
            );

            for ball in &self.balls {
                if new_ball.collides(ball) {
                    return;
                }
            }

            self.balls.push(new_ball);
        }
    }

    fn update_acceleration(&mut self) {
        if self.physics_settings.down_gravity {
            let gravity = Vector2::new(0f32, -10f32);

            for ball in &mut self.balls {
                ball.acceleration += gravity;
            }
        }

        if self.physics_settings.apply_mouse_force && let Some(cursor_pos) = self.cursor_pos {
            let force_pos = self.bounds.window_to_world(cursor_pos.x, cursor_pos.y);
            for ball in &mut self.balls {
                ball.acceleration += self.physics_settings.mouse_force_size * (force_pos - ball.position).normalize();
            }
        }

        if self.physics_settings.ball_gravity {
            let g = 10f32;
            for i in 0..self.balls.len() {
                for j in 0..i {
                    let j_to_i = self.balls[i].position - self.balls[j].position;
                    let r = j_to_i.magnitude2();
                    let j_to_i = j_to_i.normalize();
                    let mi = self.balls[i].weight();
                    let mj = self.balls[j].weight();
                    let f = g * mi * mj / r;
                    self.balls[j].acceleration += f * j_to_i / mj;
                    self.balls[i].acceleration -= f * j_to_i / mi;
                }
            }
        }
    }

    fn integrate(&mut self) {
        let delta_time = self.delta_time();
        for ball in &mut self.balls {
            match self.physics_settings.integration_type {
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
    }

    fn resolve_ball_collisions(&mut self) {
        for i in 0..self.balls.len() {
            for j in 0..i {
                let v = self.balls[i].position - self.balls[j].position;
                let center_distance = v.magnitude();
                let min_distance = self.balls[i].radius + self.balls[j].radius;
                let distance = center_distance - min_distance;
                if distance < 0f32 {
                    let n = v / center_distance;
                    let weight_sum = self.balls[i].weight() + self.balls[j].weight();

                    match self.physics_settings.integration_type {
                        IntegrationType::Euler => {
                            //self.balls[i].velocity = (self.balls[i].velocity * self.balls[i].weight()) / weight_sum;

                        },
                        IntegrationType::Verlet => {
                            let mass_ratio_i = self.balls[i].weight() / weight_sum;
                            let mass_ratio_j = self.balls[j].weight() / weight_sum;
                            let delta = 0.5f32 * self.physics_settings.response_coef * distance;

                            self.balls[i].position -= n * (mass_ratio_j * delta);
                            self.balls[j].position += n * (mass_ratio_i * delta);

                            self.balls[i].velocity = (self.balls[i].position - self.balls[i].position_old) / self.delta_time();
                            self.balls[j].velocity = (self.balls[j].position - self.balls[j].position_old) / self.delta_time();
                        },
                    }
                }
            }
        }
    }

    fn resolve_wall_collisions(&mut self) {
        for ball in &mut self.balls {
            if ball.position.y - ball.radius < self.bounds.bottom_bound() {
                ball.mirror(Line { point: Vector2::new(0f32, self.bounds.bottom_bound() + ball.radius), dir: Vector2::new(1f32, 0f32) }, self.physics_settings.response_coef);
            }
            if ball.position.y + ball.radius > self.bounds.top_bound() {
                ball.mirror(Line { point: Vector2::new(0f32, self.bounds.top_bound() - ball.radius), dir: Vector2::new(1f32, 0f32) }, self.physics_settings.response_coef);
            }
            if ball.position.x - ball.radius < self.bounds.left_bound() {
                ball.mirror(Line { point: Vector2::new(self.bounds.left_bound() + ball.radius, 0f32), dir: Vector2::new(0f32, 1f32) }, self.physics_settings.response_coef);
            }
            if ball.position.x + ball.radius > self.bounds.right_bound() {
                ball.mirror(Line { point: Vector2::new(self.bounds.right_bound() - ball.radius, 0f32), dir: Vector2::new(0f32, 1f32) }, self.physics_settings.response_coef);
            }
        }
    }
}