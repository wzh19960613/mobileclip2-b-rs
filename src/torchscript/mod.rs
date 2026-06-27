//! Runtime loader for the official `mobileclip2_b.ts` TorchScript archive.

mod keys;
mod pickle;

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek};
use std::path::Path;

use candle_core::{DType, Device, Tensor};
use zip::ZipArchive;

use crate::{Error, Result};

pub(crate) struct LoadedWeights {
    pub(crate) tensors: HashMap<String, Tensor>,
    pub(crate) weight_dtype: DType,
    pub(crate) vocab_size: usize,
}

pub(crate) fn load_mobileclip2_b(path: &Path) -> Result<LoadedWeights> {
    let file = File::open(path)?;
    let mut archive = ZipArchive::new(file)?;
    let prefix = constants_prefix(&mut archive)?;
    let pkl = read_entry(&mut archive, &format!("{prefix}constants.pkl"))?;
    let descriptors = pickle::parse_tensor_descriptors(&pkl)?;
    let specs = keys::semantic_specs();
    let mut tensors = HashMap::with_capacity(specs.len());

    for spec in specs {
        let descriptor = descriptors.get(spec.id).ok_or_else(|| {
            Error::TorchScript(format!("constant c{} not found in constants.pkl", spec.id))
        })?;
        if descriptor.dtype != pickle::StorageDtype::F32 {
            return Err(Error::TorchScript(format!(
                "constant c{} for {} has dtype {:?}; expected FloatStorage",
                spec.id, spec.key, descriptor.dtype
            )));
        }
        if descriptor.sizes != spec.shape {
            return Err(Error::TorchScript(format!(
                "shape mismatch for {} from c{}: expected {:?}, got {:?}",
                spec.key, spec.id, spec.shape, descriptor.sizes
            )));
        }

        let entry = format!("{prefix}constants/{}", descriptor.storage_key);
        let storage = read_entry(&mut archive, &entry)?;
        let tensor = tensor_from_storage_bytes(&storage, descriptor)?;
        let tensor = if spec.transpose {
            tensor.transpose(0, 1)?.contiguous()?
        } else {
            tensor
        };
        if tensors.insert(spec.key.clone(), tensor).is_some() {
            return Err(Error::TorchScript(format!(
                "duplicate semantic tensor key {}",
                spec.key
            )));
        }
    }

    let vocab_size = tensors
        .get("token_embedding.weight")
        .ok_or_else(|| Error::MissingWeight("token_embedding.weight not found".to_string()))?
        .dim(0)?;
    Ok(LoadedWeights {
        tensors,
        weight_dtype: DType::F32,
        vocab_size,
    })
}

fn tensor_from_storage_bytes(
    storage: &[u8],
    descriptor: &pickle::TensorDescriptor,
) -> Result<Tensor> {
    let item_size = descriptor.dtype.size_in_bytes();
    let tensor_numel = checked_numel(&descriptor.sizes)?;
    if descriptor.offset.checked_add(tensor_numel).ok_or_else(|| {
        Error::TorchScript(format!(
            "storage offset overflow for constants/{}",
            descriptor.storage_key
        ))
    })? > descriptor.storage_numel
    {
        return Err(Error::TorchScript(format!(
            "tensor constants/{} exceeds declared storage length",
            descriptor.storage_key
        )));
    }
    let start = descriptor.offset.checked_mul(item_size).ok_or_else(|| {
        Error::TorchScript(format!(
            "storage byte offset overflow for constants/{}",
            descriptor.storage_key
        ))
    })?;
    let len = tensor_numel.checked_mul(item_size).ok_or_else(|| {
        Error::TorchScript(format!(
            "storage byte length overflow for constants/{}",
            descriptor.storage_key
        ))
    })?;
    let end = start.checked_add(len).ok_or_else(|| {
        Error::TorchScript(format!(
            "storage byte range overflow for constants/{}",
            descriptor.storage_key
        ))
    })?;
    let bytes = storage.get(start..end).ok_or_else(|| {
        Error::TorchScript(format!(
            "storage constants/{} has {} bytes; need range {start}..{end}",
            descriptor.storage_key,
            storage.len()
        ))
    })?;
    Ok(Tensor::from_raw_buffer(
        bytes,
        descriptor.dtype.candle_dtype(),
        &descriptor.sizes,
        &Device::Cpu,
    )?)
}

fn checked_numel(shape: &[usize]) -> Result<usize> {
    shape.iter().try_fold(1usize, |acc, dim| {
        acc.checked_mul(*dim).ok_or_else(|| {
            Error::TorchScript(format!(
                "tensor shape {shape:?} element count overflows usize"
            ))
        })
    })
}

fn constants_prefix<R: Read + Seek>(archive: &mut ZipArchive<R>) -> Result<String> {
    let mut found = None;
    for index in 0..archive.len() {
        let file = archive.by_index(index)?;
        let name = file.name().to_string();
        if let Some(prefix) = name.strip_suffix("constants.pkl") {
            if found.is_some() {
                return Err(Error::TorchScript(
                    "archive has more than one constants.pkl".to_string(),
                ));
            }
            found = Some(prefix.to_string());
        }
    }
    found.ok_or_else(|| Error::TorchScript("archive constants.pkl not found".to_string()))
}

fn read_entry<R: Read + Seek>(archive: &mut ZipArchive<R>, name: &str) -> Result<Vec<u8>> {
    let mut file = archive.by_name(name)?;
    let capacity = usize::try_from(file.size()).unwrap_or(0);
    let mut bytes = Vec::with_capacity(capacity);
    file.read_to_end(&mut bytes)?;
    Ok(bytes)
}
