//! Opcode stack machine for the small pickle subset used by constants.pkl.

use std::collections::HashMap;

use super::{TensorDescriptor, Value, parse_rebuild_tensor_args};
use crate::{Error, Result};

pub(super) struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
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

    pub(super) fn parse(mut self) -> Result<Vec<TensorDescriptor>> {
        while self.pos < self.bytes.len() {
            let op = self.read_u8()?;
            match op {
                0x80 => {
                    self.read_u8()?;
                }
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
                b')' => self.stack.push(Value::Tuple(Vec::new())),
                b'R' => self.reduce()?,
                0x89 => self.stack.push(Value::Bool),
                b'Q' => {}
                b'.' => return Ok(self.tensors),
                other => {
                    return Err(Error::TorchScript(format!(
                        "unsupported pickle opcode 0x{other:02x} at offset {}",
                        self.pos.saturating_sub(1)
                    )));
                }
            }
        }
        Err(Error::TorchScript(
            "constants.pkl ended without STOP opcode".to_string(),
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
            self.stack.push(Value::Tensor);
        } else {
            self.stack.push(Value::Reduced);
        }
        Ok(())
    }

    fn finish_tuple(&mut self) -> Result<()> {
        let items = std::mem::take(&mut self.stack);
        let mut outer = self
            .marks
            .pop()
            .ok_or_else(|| Error::TorchScript("pickle TUPLE without matching MARK".to_string()))?;
        outer.push(Value::Tuple(items));
        self.stack = outer;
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

    fn read_u8(&mut self) -> Result<u8> {
        let byte = *self
            .bytes
            .get(self.pos)
            .ok_or_else(|| Error::TorchScript("unexpected end of constants.pkl".to_string()))?;
        self.pos += 1;
        Ok(byte)
    }

    fn read_u16(&mut self) -> Result<u16> {
        let bytes = self.read_exact(2)?;
        Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
    }

    fn read_i32(&mut self) -> Result<i32> {
        let bytes = self.read_exact(4)?;
        Ok(i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    fn read_u32(&mut self) -> Result<u32> {
        let bytes = self.read_exact(4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    fn read_line(&mut self) -> Result<String> {
        let rest = self
            .bytes
            .get(self.pos..)
            .ok_or_else(|| Error::TorchScript("unexpected end of constants.pkl".to_string()))?;
        let len = rest.iter().position(|b| *b == b'\n').ok_or_else(|| {
            Error::TorchScript("pickle GLOBAL line is not newline-terminated".to_string())
        })?;
        let line = self.read_utf8(len)?;
        self.read_u8()?;
        Ok(line)
    }

    fn read_utf8(&mut self, len: usize) -> Result<String> {
        let bytes = self.read_exact(len)?;
        std::str::from_utf8(bytes)
            .map(|s| s.to_string())
            .map_err(|err| Error::TorchScript(format!("invalid utf-8 in constants.pkl: {err}")))
    }

    fn read_exact(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| Error::TorchScript("pickle read offset overflow".to_string()))?;
        let bytes = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| Error::TorchScript("unexpected end of constants.pkl".to_string()))?;
        self.pos = end;
        Ok(bytes)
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
