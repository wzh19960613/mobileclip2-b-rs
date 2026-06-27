//! Byte readers for the PyTorch pickle parser.

use super::parser::Parser;
use crate::{Error, Result};

impl<'a> Parser<'a> {
    pub(super) fn read_u8(&mut self) -> Result<u8> {
        let byte = *self
            .bytes
            .get(self.pos)
            .ok_or_else(|| Error::TorchScript("unexpected end of data.pkl".to_string()))?;
        self.pos += 1;
        Ok(byte)
    }

    pub(super) fn read_u16(&mut self) -> Result<u16> {
        let bytes = self.read_exact(2)?;
        Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
    }

    pub(super) fn read_i32(&mut self) -> Result<i32> {
        let bytes = self.read_exact(4)?;
        Ok(i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    pub(super) fn read_u32(&mut self) -> Result<u32> {
        let bytes = self.read_exact(4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    pub(super) fn read_line(&mut self) -> Result<String> {
        let rest = self
            .bytes
            .get(self.pos..)
            .ok_or_else(|| Error::TorchScript("unexpected end of data.pkl".to_string()))?;
        let len = rest.iter().position(|b| *b == b'\n').ok_or_else(|| {
            Error::TorchScript("pickle GLOBAL line is not newline-terminated".to_string())
        })?;
        let line = self.read_utf8(len)?;
        self.read_u8()?;
        Ok(line)
    }

    pub(super) fn read_utf8(&mut self, len: usize) -> Result<String> {
        let bytes = self.read_exact(len)?;
        std::str::from_utf8(bytes)
            .map(|s| s.to_string())
            .map_err(|err| Error::TorchScript(format!("invalid utf-8 in data.pkl: {err}")))
    }

    fn read_exact(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| Error::TorchScript("pickle read offset overflow".to_string()))?;
        let bytes = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| Error::TorchScript("unexpected end of data.pkl".to_string()))?;
        self.pos = end;
        Ok(bytes)
    }
}
