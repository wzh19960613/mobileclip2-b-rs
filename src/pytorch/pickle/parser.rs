//! Pickle opcode stack machine for PyTorch state_dict files.

use std::collections::HashMap;

use super::{
    TensorDescriptor, TensorRecord, Value, append_pairs, matches_global, parse_rebuild_tensor_args,
};
use crate::{Error, Result};

pub(super) struct Parser<'a> {
    pub(super) bytes: &'a [u8],
    pub(super) pos: usize,
    stack: Vec<Value>,
    marks: Vec<Vec<Value>>,
    memo: HashMap<u32, Value>,
    tensors: Vec<TensorDescriptor>,
}

impl<'a> Parser<'a> {
    pub(super) fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            pos: 0,
            stack: Vec::new(),
            marks: Vec::new(),
            memo: HashMap::new(),
            tensors: Vec::new(),
        }
    }

    pub(super) fn parse(mut self) -> Result<Vec<TensorRecord>> {
        while self.pos < self.bytes.len() {
            let op = self.read_u8()?;
            match op {
                0x80 => {
                    self.read_u8()?;
                }
                b'}' => self.stack.push(Value::Dict(Vec::new())),
                b'(' => self.marks.push(std::mem::take(&mut self.stack)),
                b'c' => {
                    let module = self.read_line()?;
                    let name = self.read_line()?;
                    self.stack.push(Value::Global { module, name });
                }
                b'X' => {
                    let len = self.read_u32()? as usize;
                    let text = self.read_utf8(len)?;
                    self.stack.push(Value::String(text));
                }
                b'J' => {
                    let value = self.read_i32()? as i64;
                    self.push_int(value);
                }
                b'M' => {
                    let value = self.read_u16()? as i64;
                    self.push_int(value);
                }
                b'K' => {
                    let value = self.read_u8()? as i64;
                    self.push_int(value);
                }
                b'q' => {
                    let index = self.read_u8()? as u32;
                    self.memo_stack_top(index)?;
                }
                b'r' => {
                    let index = self.read_u32()?;
                    self.memo_stack_top(index)?;
                }
                b'h' => {
                    let index = self.read_u8()? as u32;
                    self.get_memo(index)?;
                }
                b'j' => {
                    let index = self.read_u32()?;
                    self.get_memo(index)?;
                }
                b't' => self.finish_tuple()?,
                0x85 => self.finish_tuple_n(1)?,
                0x86 => self.finish_tuple_n(2)?,
                0x87 => self.finish_tuple_n(3)?,
                b')' => self.stack.push(Value::Tuple(Vec::new())),
                b'R' => self.reduce()?,
                0x89 | 0x88 => self.stack.push(Value::Bool),
                b'Q' => {}
                b'u' => self.set_items()?,
                b's' => self.set_item()?,
                b'.' => return self.finish_records(),
                other => {
                    return Err(Error::TorchScript(format!(
                        "unsupported PyTorch pickle opcode 0x{other:02x} at offset {}",
                        self.pos.saturating_sub(1)
                    )));
                }
            }
        }
        Err(Error::TorchScript(
            "PyTorch data.pkl ended without STOP opcode".to_string(),
        ))
    }

    fn push_int(&mut self, value: i64) {
        self.stack.push(Value::Int(value));
    }

    fn reduce(&mut self) -> Result<()> {
        let args = self.pop_value("REDUCE args")?;
        let func = self.pop_value("REDUCE function")?;
        if matches_global(&func, "torch._utils", "_rebuild_tensor_v2") {
            let descriptor = parse_rebuild_tensor_args(args)?;
            self.tensors.push(descriptor);
            self.stack.push(Value::Tensor(self.tensors.len() - 1));
        } else {
            self.stack.push(Value::Reduced);
        }
        Ok(())
    }

    fn set_items(&mut self) -> Result<()> {
        let items = std::mem::take(&mut self.stack);
        let mut outer = self
            .marks
            .pop()
            .ok_or_else(|| Error::TorchScript("pickle SETITEMS without MARK".to_string()))?;
        let dict = outer
            .pop()
            .ok_or_else(|| Error::TorchScript("pickle SETITEMS missing dict".to_string()))?;
        let mut pairs = match dict {
            Value::Dict(pairs) => pairs,
            _ => {
                return Err(Error::TorchScript(
                    "pickle SETITEMS target is not dict".to_string(),
                ));
            }
        };
        append_pairs(&mut pairs, items)?;
        outer.push(Value::Dict(pairs));
        self.stack = outer;
        Ok(())
    }

    fn set_item(&mut self) -> Result<()> {
        let value = self.pop_value("SETITEM value")?;
        let key = self.pop_value("SETITEM key")?;
        let dict = self.pop_value("SETITEM dict")?;
        let mut pairs = match dict {
            Value::Dict(pairs) => pairs,
            _ => {
                return Err(Error::TorchScript(
                    "pickle SETITEM target is not dict".to_string(),
                ));
            }
        };
        append_pairs(&mut pairs, vec![key, value])?;
        self.stack.push(Value::Dict(pairs));
        Ok(())
    }

    fn finish_records(self) -> Result<Vec<TensorRecord>> {
        let Some(Value::Dict(pairs)) = self.stack.into_iter().next() else {
            return Err(Error::TorchScript(
                "PyTorch data.pkl did not produce a dict".to_string(),
            ));
        };
        pairs
            .into_iter()
            .map(|(name, index)| {
                let descriptor = self.tensors.get(index).cloned().ok_or_else(|| {
                    Error::TorchScript(format!("tensor index {index} is out of bounds"))
                })?;
                Ok(TensorRecord { name, descriptor })
            })
            .collect()
    }

    fn finish_tuple(&mut self) -> Result<()> {
        let items = std::mem::take(&mut self.stack);
        let mut outer = self
            .marks
            .pop()
            .ok_or_else(|| Error::TorchScript("pickle TUPLE without MARK".to_string()))?;
        outer.push(Value::Tuple(items));
        self.stack = outer;
        Ok(())
    }

    fn finish_tuple_n(&mut self, n: usize) -> Result<()> {
        if self.stack.len() < n {
            return Err(Error::TorchScript(format!(
                "pickle TUPLE{n} with stack underflow"
            )));
        }
        let start = self.stack.len() - n;
        let items = self.stack.split_off(start);
        self.stack.push(Value::Tuple(items));
        Ok(())
    }

    fn memo_stack_top(&mut self, index: u32) -> Result<()> {
        let value = self.stack.last().cloned().ok_or_else(|| {
            Error::TorchScript(format!("pickle memo write {index} with empty stack"))
        })?;
        self.memo.insert(index, value);
        Ok(())
    }

    fn get_memo(&mut self, index: u32) -> Result<()> {
        let value = self.memo.get(&index).cloned().ok_or_else(|| {
            Error::TorchScript(format!("pickle memo index {index} is not defined"))
        })?;
        self.stack.push(value);
        Ok(())
    }

    fn pop_value(&mut self, label: &str) -> Result<Value> {
        self.stack.pop().ok_or_else(|| {
            Error::TorchScript(format!("pickle stack underflow while reading {label}"))
        })
    }
}
