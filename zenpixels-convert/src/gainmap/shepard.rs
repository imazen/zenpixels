//! Corner-registered four-neighbour inverse-distance sampling used by libultrahdr.

use alloc::vec::Vec;

use super::{ConvertError, err_at};
use whereat::At;

#[derive(Clone, Debug)]
pub(super) struct Shepard {
    x: Axis,
    y: Axis,
    weights: Vec<[f32; 4]>,
    scale: usize,
}

#[derive(Clone, Copy, Debug)]
struct Axis {
    source: u32,
    scale: f32,
}

impl Axis {
    fn new(source: u32, destination: u32) -> Self {
        Self {
            source,
            scale: destination as f32 / source as f32,
        }
    }

    fn sample(self, output: u32) -> (usize, usize, [f32; 2]) {
        let pos = output as f32 / self.scale;
        let lo = (pos as u32).min(self.source - 1);
        let hi = lo.saturating_add(1).min(self.source - 1);
        (lo as usize, hi as usize, [pos - lo as f32, pos - hi as f32])
    }
}

impl Shepard {
    pub(super) fn new(
        width: u32,
        height: u32,
        map_width: u32,
        map_height: u32,
    ) -> Result<Self, At<ConvertError>> {
        let x = Axis::new(map_width, width);
        let y = Axis::new(map_height, height);
        let scale = width / map_width;
        let same_integral_scale = scale != 0
            && width == map_width * scale
            && height / map_height == scale
            && height == map_height * scale;
        let mut weights = Vec::new();
        // Common exact ratios have periodic phases. Cap the table at 16 KiB
        // and fall back to on-demand weights for other geometries.
        if same_integral_scale && scale <= 16 {
            let entries = (4 * scale * scale) as usize;
            weights
                .try_reserve_exact(entries)
                .map_err(|_| err_at(ConvertError::AllocationFailed))?;
            for bottom in [false, true] {
                for right in [false, true] {
                    for iy in 0..scale {
                        for ix in 0..scale {
                            weights.push(corner_weights(
                                ix as f32 / scale as f32,
                                iy as f32 / scale as f32,
                                right,
                                bottom,
                            ));
                        }
                    }
                }
            }
        }
        Ok(Self {
            x,
            y,
            scale: if same_integral_scale {
                scale as usize
            } else {
                0
            },
            weights,
        })
    }

    pub(super) fn rows(&self, y: u32) -> (u32, u32) {
        if self.scale == 0 {
            let (top, bottom, _) = self.y.sample(y);
            (top as u32, bottom as u32)
        } else {
            let top = y / self.scale as u32;
            (top, (top + 1).min(self.y.source - 1))
        }
    }

    pub(super) fn blend(&self, y: u32, top: &[f32], bottom: &[f32], dst: &mut [f32]) {
        if self.scale == 0 {
            let (_, _, dy) = self.y.sample(y);
            for (x, out) in dst.iter_mut().enumerate() {
                let (left, right, dx) = self.x.sample(x as u32);
                let weights = fractional_weights(dx, dy);
                *out = blend(weights, top[left], bottom[left], top[right], bottom[right]);
            }
            return;
        }

        let (lo, hi) = self.rows(y);
        let at_bottom = lo == hi;
        let scale = self.scale;
        if self.weights.is_empty() {
            let fy = (y as usize % scale) as f32 / scale as f32;
            for (cell, dst) in dst.chunks_exact_mut(scale).enumerate() {
                let next = (cell + 1).min(top.len() - 1);
                for (ix, out) in dst.iter_mut().enumerate() {
                    let weights =
                        corner_weights(ix as f32 / scale as f32, fy, next == cell, at_bottom);
                    *out = blend(weights, top[cell], bottom[cell], top[next], bottom[next]);
                }
            }
            return;
        }
        let row = usize::from(at_bottom) * 2 * scale * scale + (y as usize % scale) * scale;
        let interior = &self.weights[row..row + scale];
        let edge = &self.weights[row + scale * scale..row + scale * scale + scale];
        let last = top.len() - 1;
        let (body, tail) = dst.split_at_mut(last * scale);
        for ((dst, top), bottom) in body
            .chunks_exact_mut(scale)
            .zip(top.windows(2))
            .zip(bottom.windows(2))
        {
            for (out, &weights) in dst.iter_mut().zip(interior) {
                *out = blend(weights, top[0], bottom[0], top[1], bottom[1]);
            }
        }
        for (out, &weights) in tail.iter_mut().zip(edge) {
            *out = blend(weights, top[last], bottom[last], top[last], bottom[last]);
        }
    }
}

#[inline]
fn blend([a, b, c, d]: [f32; 4], tl: f32, bl: f32, tr: f32, br: f32) -> f32 {
    (tl * a + bl * b + tr * c + br * d).clamp(0.0, 1.0)
}

fn corner_weights(x: f32, y: f32, right: bool, bottom: bool) -> [f32; 4] {
    if x == 0.0 && y == 0.0 {
        return [1.0, 0.0, 0.0, 0.0];
    }
    let dx = if right { x } else { x - 1.0 };
    let dy = if bottom { y } else { y - 1.0 };
    let [x, y, dx, dy] = [x * x, y * y, dx * dx, dy * dy];
    normalize([y + x, dy + x, y + dx, dy + dx].map(libm::sqrtf))
}

#[inline]
fn fractional_weights([x, dx]: [f32; 2], [y, dy]: [f32; 2]) -> [f32; 4] {
    if x == 0.0 && y == 0.0 {
        return [1.0, 0.0, 0.0, 0.0];
    }
    // libultrahdr's fractional sampler uses wider squared distances and
    // converts the square root to f32 before normalizing.
    let [x, dx, y, dy] = [x, dx, y, dy].map(|v| f64::from(v) * f64::from(v));
    normalize([y + x, dy + x, y + dx, dy + dx].map(|v| libm::sqrt(v) as f32))
}

#[inline]
fn normalize([a, b, c, d]: [f32; 4]) -> [f32; 4] {
    let [a, b, c, d] = [a, b, c, d].map(|distance| 1.0 / distance);
    let sum = a + b + c + d;
    [a / sum, b / sum, c / sum, d / sum]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn libultrahdr_cpu_sampler_matches_exact_and_fractional_grids() {
        // Normalized samples from libultrahdr's sampleMap on a 2x2 U8
        // checkerboard, using its integral LUT at 4x and float sampler at 4.5x.
        for (side, expected) in [
            (8, [0.401_491_6_f32, 0.309_017, 0.427_050_98, 0.0]),
            (9, [0.376_696_8_f32, 0.342_051_24, 0.427_451_46, 0.0]),
            (34, [0.142_406_82_f32, 0.396_188_3, 0.566_350_4, 0.0]),
        ] {
            let sampler = Shepard::new(side, side, 2, 2).unwrap();
            let map = [[0.0, 1.0], [1.0, 0.0]];
            let mut row = [0.0_f32; 34];
            let edge = if side == 34 { 33 } else { 7 };
            let points = [(1, 1), (3, 5), (edge, 3), (edge, edge as u32)];
            for ((x, y), oracle) in points.into_iter().zip(expected) {
                let (top, bottom) = sampler.rows(y);
                sampler.blend(
                    y,
                    &map[top as usize],
                    &map[bottom as usize],
                    &mut row[..side as usize],
                );
                assert_eq!(row[x].to_bits(), oracle.to_bits(), "side {side}, ({x},{y})");
            }
        }
    }
}
