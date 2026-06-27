//! PyTorch zip archive tensor loading.

use std::collections::HashMap;
use std::io::{Read, Seek};

use candle_core::{Device, Tensor};
use zip::ZipArchive;

use crate::{Error, Result};

pub(super) fn read_records<R: Read + Seek>(
    archive: &mut ZipArchive<R>,
) -> Result<(String, HashMap<String, super::pickle::TensorDescriptor>)> {
    let prefix = checkpoint_prefix(archive)?;
    let pkl = read_entry(archive, &format!("{prefix}data.pkl"))?;
    let records = super::pickle::parse_tensor_records(&pkl)?
        .into_iter()
        .map(|record| (record.name.clone(), record.descriptor))
        .collect::<HashMap<_, _>>();
    Ok((prefix, records))
}

pub(super) fn load_tensor<R: Read + Seek>(
    archive: &mut ZipArchive<R>,
    prefix: &str,
    records: &HashMap<String, super::pickle::TensorDescriptor>,
    source_key: &str,
) -> Result<Tensor> {
    let descriptor = records
        .get(source_key)
        .ok_or_else(|| Error::MissingWeight(format!("{source_key} not found in .pt checkpoint")))?;
    if descriptor.dtype != super::pickle::StorageDtype::F32 {
        return Err(Error::TorchScript(format!(
            "{source_key} has dtype {:?}; expected FloatStorage",
            descriptor.dtype
        )));
    }
    let storage = read_entry(archive, &format!("{prefix}data/{}", descriptor.storage_key))?;
    tensor_from_storage_bytes(&storage, descriptor)
}

fn tensor_from_storage_bytes(
    storage: &[u8],
    descriptor: &super::pickle::TensorDescriptor,
) -> Result<Tensor> {
    let item_size = descriptor.dtype.size_in_bytes();
    let tensor_numel = checked_numel(&descriptor.sizes)?;
    let start = descriptor.offset.checked_mul(item_size).ok_or_else(|| {
        Error::TorchScript(format!(
            "storage byte offset overflow for {}",
            descriptor.storage_key
        ))
    })?;
    let len = tensor_numel.checked_mul(item_size).ok_or_else(|| {
        Error::TorchScript(format!(
            "storage byte length overflow for {}",
            descriptor.storage_key
        ))
    })?;
    let end = start.checked_add(len).ok_or_else(|| {
        Error::TorchScript(format!(
            "storage byte range overflow for {}",
            descriptor.storage_key
        ))
    })?;
    let bytes = storage.get(start..end).ok_or_else(|| {
        Error::TorchScript(format!(
            "storage {} has {} bytes; need range {start}..{end}",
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

fn checkpoint_prefix<R: Read + Seek>(archive: &mut ZipArchive<R>) -> Result<String> {
    let mut found = None;
    for index in 0..archive.len() {
        let file = archive.by_index(index)?;
        let name = file.name().to_string();
        if let Some(prefix) = name.strip_suffix("data.pkl") {
            if found.is_some() {
                return Err(Error::TorchScript(
                    "archive has more than one data.pkl".to_string(),
                ));
            }
            found = Some(prefix.to_string());
        }
    }
    found.ok_or_else(|| Error::TorchScript("PyTorch archive data.pkl not found".to_string()))
}

fn read_entry<R: Read + Seek>(archive: &mut ZipArchive<R>, name: &str) -> Result<Vec<u8>> {
    let mut file = archive.by_name(name)?;
    let capacity = usize::try_from(file.size()).unwrap_or(0);
    let mut bytes = Vec::with_capacity(capacity);
    file.read_to_end(&mut bytes)?;
    Ok(bytes)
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
