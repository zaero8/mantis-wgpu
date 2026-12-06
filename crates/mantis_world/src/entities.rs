use crate::{BspError, MapSpawn, Vec3};
use std::borrow::Cow;

/// Decode the authored start from Quake's quoted entity lump. World geometry
/// and original text stay intact in the prepared source.
pub(crate) fn player_start(bytes: &[u8]) -> Result<Option<MapSpawn>, BspError> {
    let mut text = EntityText { bytes, at: 0 };
    let mut start = None;
    while let Some(next) = text.peek() {
        if next != b'{' {
            return Err(text.error());
        }
        text.at += 1;
        let mut classname = None;
        let mut origin = None;
        let mut angle = None;
        loop {
            match text.peek() {
                Some(b'}') => {
                    text.at += 1;
                    break;
                }
                Some(b'"') => {
                    let key = text.quoted()?;
                    let value = text.quoted()?;
                    match key.as_ref() {
                        b"classname" => classname = Some(value),
                        b"origin" => origin = Some(value),
                        b"angle" => angle = Some(value),
                        _ => {}
                    }
                }
                _ => return Err(text.error()),
            }
        }
        if start.is_none() && classname.as_deref() == Some(&b"info_player_start"[..]) {
            if let Some(position) = origin.as_deref().and_then(position) {
                let yaw = angle.as_deref().and_then(number).unwrap_or(0.0).to_radians();
                start = Some(MapSpawn { position, yaw });
            }
        }
    }
    Ok(start)
}

fn number(bytes: &[u8]) -> Option<f64> {
    let value: f64 = std::str::from_utf8(bytes).ok()?.trim().parse().ok()?;
    value.is_finite().then_some(value)
}

fn position(bytes: &[u8]) -> Option<Vec3> {
    let mut words = std::str::from_utf8(bytes).ok()?.split_ascii_whitespace();
    let x: f64 = words.next()?.parse().ok()?;
    let y: f64 = words.next()?.parse().ok()?;
    let z: f64 = words.next()?.parse().ok()?;
    let position = Vec3::new(x, z, -y);
    (words.next().is_none() && position.is_finite()).then_some(position)
}

struct EntityText<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> EntityText<'a> {
    fn error(&self) -> BspError {
        BspError::InvalidEntities(self.at)
    }

    fn peek(&mut self) -> Option<u8> {
        loop {
            match self.bytes.get(self.at).copied()? {
                byte if byte.is_ascii_whitespace() || byte == 0 => self.at += 1,
                b'/' if self.bytes.get(self.at + 1) == Some(&b'/') => {
                    while self.bytes.get(self.at).is_some_and(|&c| c != b'\n') {
                        self.at += 1;
                    }
                }
                byte => return Some(byte),
            }
        }
    }

    fn quoted(&mut self) -> Result<Cow<'a, [u8]>, BspError> {
        if self.peek() != Some(b'"') {
            return Err(self.error());
        }
        self.at += 1;
        let start = self.at;
        let mut decoded: Option<Vec<u8>> = None;
        while let Some(&byte) = self.bytes.get(self.at) {
            match byte {
                b'"' => {
                    let end = self.at;
                    self.at += 1;
                    return Ok(match decoded {
                        Some(value) => Cow::Owned(value),
                        None => Cow::Borrowed(&self.bytes[start..end]),
                    });
                }
                b'\\' if matches!(self.bytes.get(self.at + 1).copied(), Some(b'"' | b'\\')) => {
                    let output = decoded.get_or_insert_with(|| self.bytes[start..self.at].to_vec());
                    output.push(self.bytes[self.at + 1]);
                    self.at += 2;
                }
                b'\0' => return Err(self.error()),
                byte => {
                    if let Some(output) = &mut decoded {
                        output.push(byte);
                    }
                    self.at += 1;
                }
            }
        }
        Err(self.error())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_first_usable_spawn_and_converts_source_coordinates() {
        let text = br#"
            // compiled entity data
            { "classname" "worldspawn" "message" "demo \"room\"" }
            { "classname" "info_player_start" "origin" "unknown" }
            { "origin" "10 -20 30" "angle" "90" "classname" "info_player_start" }
        "#;
        let spawn = player_start(text).unwrap().unwrap();
        assert_eq!(spawn.position, Vec3::new(10.0, 30.0, 20.0));
        assert_eq!(spawn.yaw, 90.0_f64.to_radians());
        assert!(matches!(player_start(b"{ \"origin\" \"unfinished"), Err(BspError::InvalidEntities(_))));
    }
}
