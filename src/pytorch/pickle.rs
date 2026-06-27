//! Minimal parser for PyTorch `data.pkl` state_dict files.

mod parser;
mod reader;

use candle_core::DType;

use crate::{Error, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StorageDtype {
    F32,
    F64,
    I64,
    I32,
}

impl StorageDtype {
    pub(crate) fn candle_dtype(self) -> DType {
        match self {
            Self::F32 => DType::F32,
            Self::F64 => DType::F64,
            Self::I64 => DType::I64,
            Self::I32 => DType::I32,
        }
    }

    pub(crate) fn size_in_bytes(self) -> usize {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::F64 | Self::I64 => 8,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct TensorDescriptor {
    pub(crate) storage_key: String,
    pub(crate) dtype: StorageDtype,
    pub(crate) offset: usize,
    pub(crate) sizes: Vec<usize>,
}

#[derive(Debug, Clone)]
pub(crate) struct TensorRecord {
    pub(crate) name: String,
    pub(crate) descriptor: TensorDescriptor,
}

#[derive(Debug, Clone)]
enum Value {
    Global { module: String, name: String },
    String(String),
    Int(i64),
    Bool,
    Tuple(Vec<Value>),
    Dict(Vec<(String, usize)>),
    Tensor(usize),
    Reduced,
}

pub(crate) fn parse_tensor_records(pkl: &[u8]) -> Result<Vec<TensorRecord>> {
    parser::Parser::new(pkl).parse()
}

fn append_pairs(pairs: &mut Vec<(String, usize)>, items: Vec<Value>) -> Result<()> {
    let chunks = items.chunks_exact(2);
    if !chunks.remainder().is_empty() {
        return Err(Error::TorchScript(
            "pickle dict items are not key/value pairs".to_string(),
        ));
    }
    for pair in chunks {
        let key = match &pair[0] {
            Value::String(key) => key.clone(),
            _ => {
                return Err(Error::TorchScript(
                    "pickle dict key is not string".to_string(),
                ));
            }
        };
        let index = match pair[1] {
            Value::Tensor(index) => index,
            _ => {
                return Err(Error::TorchScript(format!(
                    "pickle dict value for {key} is not a tensor"
                )));
            }
        };
        pairs.push((key, index));
    }
    Ok(())
}

fn parse_rebuild_tensor_args(args: Value) -> Result<TensorDescriptor> {
    let items = expect_tuple(args, "_rebuild_tensor_v2 args")?;
    if items.len() != 6 {
        return Err(Error::TorchScript(format!(
            "_rebuild_tensor_v2 expected 6 args, got {}",
            items.len()
        )));
    }
    let (storage_key, dtype) = parse_storage(&items[0])?;
    let offset = expect_usize(&items[1], "tensor storage offset")?;
    let sizes = tuple_to_usizes(&items[2], "tensor sizes")?;
    Ok(TensorDescriptor {
        storage_key,
        dtype,
        offset,
        sizes,
    })
}

fn parse_storage(value: &Value) -> Result<(String, StorageDtype)> {
    let Value::Tuple(items) = value else {
        return Err(Error::TorchScript(
            "tensor persistent storage id is not a tuple".to_string(),
        ));
    };
    if items.len() != 5 {
        return Err(Error::TorchScript(format!(
            "tensor persistent storage id expected 5 fields, got {}",
            items.len()
        )));
    }
    let dtype = parse_storage_dtype(&items[1])?;
    let storage_key = expect_string(&items[2], "storage key")?.to_string();
    Ok((storage_key, dtype))
}

fn parse_storage_dtype(value: &Value) -> Result<StorageDtype> {
    let Value::Global { name, .. } = value else {
        return Err(Error::TorchScript(
            "storage dtype is not a GLOBAL reference".to_string(),
        ));
    };
    match name.as_str() {
        "FloatStorage" => Ok(StorageDtype::F32),
        "DoubleStorage" => Ok(StorageDtype::F64),
        "LongStorage" => Ok(StorageDtype::I64),
        "IntStorage" => Ok(StorageDtype::I32),
        dtype => Err(Error::TorchScript(format!(
            "unsupported PyTorch storage dtype {dtype}"
        ))),
    }
}

fn tuple_to_usizes(value: &Value, label: &str) -> Result<Vec<usize>> {
    expect_tuple_ref(value, label)?
        .iter()
        .map(|item| expect_usize(item, label))
        .collect()
}

fn expect_tuple(value: Value, label: &str) -> Result<Vec<Value>> {
    match value {
        Value::Tuple(items) => Ok(items),
        _ => Err(Error::TorchScript(format!("{label} is not a tuple"))),
    }
}

fn expect_tuple_ref<'a>(value: &'a Value, label: &str) -> Result<&'a [Value]> {
    match value {
        Value::Tuple(items) => Ok(items),
        _ => Err(Error::TorchScript(format!("{label} is not a tuple"))),
    }
}

fn expect_string<'a>(value: &'a Value, label: &str) -> Result<&'a str> {
    match value {
        Value::String(text) => Ok(text),
        _ => Err(Error::TorchScript(format!("{label} is not a string"))),
    }
}

fn expect_usize(value: &Value, label: &str) -> Result<usize> {
    match value {
        Value::Int(value) if *value >= 0 => usize::try_from(*value)
            .map_err(|err| Error::TorchScript(format!("{label} does not fit in usize: {err}"))),
        Value::Int(value) => Err(Error::TorchScript(format!(
            "{label} must be non-negative, got {value}"
        ))),
        _ => Err(Error::TorchScript(format!("{label} is not an integer"))),
    }
}

fn matches_global(value: &Value, module: &str, name: &str) -> bool {
    matches!(
        value,
        Value::Global {
            module: actual_module,
            name: actual_name,
        } if actual_module == module && actual_name == name
    )
}
