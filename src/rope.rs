use std::collections::HashMap;
use std::sync::Mutex;

use burn::prelude::*;

#[derive(Debug)]
pub struct RopeCache<B: Backend> {
    cache: HashMap<(u64, usize), (Tensor<B, 4>, Tensor<B, 4>)>,
}

impl<B: Backend> RopeCache<B> {
    pub fn new() -> Self {
        Self {
            cache: HashMap::new(),
        }
    }

    pub fn get_or_compute(
        &mut self,
        seq_len: usize,
        theta: f64,
        head_dim: usize,
        device: &B::Device,
    ) -> (Tensor<B, 4>, Tensor<B, 4>) {
        let key = (theta.to_bits(), seq_len);

        if let Some((cos, sin)) = self.cache.get(&key) {
            return (cos.clone(), sin.clone());
        }

        let half_dim = head_dim / 2;

        let inv_freq: Vec<f32> = (0..half_dim)
            .map(|i| 1.0 / (theta as f32).powf(2.0 * i as f32 / head_dim as f32))
            .collect();
        let inv_freq =
            Tensor::<B, 1>::from_floats(inv_freq.as_slice(), device).reshape([1, half_dim]);

        let positions: Vec<f32> = (0..seq_len).map(|p| p as f32).collect();
        let positions =
            Tensor::<B, 1>::from_floats(positions.as_slice(), device).reshape([seq_len, 1]);

        let angles = positions.matmul(inv_freq);
        let cos = angles.clone().cos().reshape([1, seq_len, 1, half_dim]);
        let sin = angles.sin().reshape([1, seq_len, 1, half_dim]);

        self.cache.insert(key, (cos.clone(), sin.clone()));

        (cos, sin)
    }
}

impl<B: Backend> Default for RopeCache<B> {
    fn default() -> Self {
        Self::new()
    }
}

impl<B: Backend> Clone for RopeCache<B> {
    fn clone(&self) -> Self {
        Self {
            cache: self.cache.clone(),
        }
    }
}

pub type SharedRopeCache<B> = Mutex<RopeCache<B>>;

pub fn new_shared_rope_cache<B: Backend>() -> SharedRopeCache<B> {
    Mutex::new(RopeCache::new())
}

pub fn apply_rope<B: Backend>(
    x: Tensor<B, 4>,
    cos: Tensor<B, 4>,
    sin: Tensor<B, 4>,
) -> Tensor<B, 4> {
    let [batch, seq_len, num_heads, head_dim] = x.dims();
    let half_dim = head_dim / 2;

    let x1 = x
        .clone()
        .slice([0..batch, 0..seq_len, 0..num_heads, 0..half_dim]);
    let x2 = x.slice([0..batch, 0..seq_len, 0..num_heads, half_dim..head_dim]);

    let y1 = x1.clone() * cos.clone() - x2.clone() * sin.clone();
    let y2 = x1 * sin + x2 * cos;

    Tensor::cat(vec![y1, y2], 3)
}

pub fn apply_rope_cached<B: Backend>(
    x: Tensor<B, 4>,
    seq_len: usize,
    theta: f64,
    head_dim: usize,
    device: &B::Device,
    cache: &mut RopeCache<B>,
) -> Tensor<B, 4> {
    let (cos, sin) = cache.get_or_compute(seq_len, theta, head_dim, device);
    apply_rope(x, cos, sin)
}
