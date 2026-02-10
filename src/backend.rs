use burn::prelude::*;

#[cfg(feature = "cuda")]
pub type MyBackend = burn::backend::Cuda;

#[cfg(feature = "tch")]
pub type MyBackend = burn::backend::LibTorch;

#[cfg(feature = "wgpu")]
pub type MyBackend = burn::backend::Wgpu;

#[cfg(feature = "ndarray")]
pub type MyBackend = burn::backend::NdArray;

pub type MyAutodiffBackend = burn::backend::Autodiff<MyBackend>;

/// Create the default device for the active backend.
pub fn default_device() -> <MyBackend as Backend>::Device {
    #[cfg(feature = "cuda")]
    {
        burn::backend::cuda::CudaDevice::new(0)
    }

    #[cfg(feature = "tch")]
    {
        burn::backend::libtorch::LibTorchDevice::Cuda(0)
    }

    #[cfg(feature = "wgpu")]
    {
        burn::backend::wgpu::WgpuDevice::default()
    }

    #[cfg(feature = "ndarray")]
    {
        burn::backend::ndarray::NdArrayDevice::default()
    }
}

/// Create a list of devices for multi-GPU training.
/// Falls back to a single default device for non-CUDA backends.
pub fn training_devices(num_gpus: usize) -> Vec<<MyBackend as Backend>::Device> {
    #[cfg(feature = "cuda")]
    {
        (0..num_gpus)
            .map(|i| burn::backend::cuda::CudaDevice::new(i))
            .collect()
    }

    #[cfg(not(feature = "cuda"))]
    {
        let _ = num_gpus;
        vec![default_device()]
    }
}
