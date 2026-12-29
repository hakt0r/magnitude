//! MiniCPM4 XML wire helpers and a small XML reader for tool calls.

pub fn has_xml_illegal_char(text: &str) -> bool {
    for ch in text.chars() {
        let cp = ch as u32;
        if cp == 0x09 || cp == 0x0A || cp == 0x0D {
            continue;
        }
        let legal = (0x20..=0xD7FF).contains(&cp)
            || (0xE000..=0xFFFD).contains(&cp)
            || (0x10000..=0x10FFFF).contains(&cp);
        if !legal {
            return true;
        }
    }
    false
}

pub fn encode_string_body(text: &str) -> String {
    if text.contains('\r') || text.contains("]]>") {
        return xml_escape(text).replace('\r', "&#13;");
    }
    if text.contains('<') || text.contains('&') || text.contains('\n') {
        return format!("<![CDATA[{text}]]>");
    }
    text.to_owned()
}

pub fn quote_attr(value: &str) -> String {
    let quote = if value.contains('"') && !value.contains('\'') {
        '\''
    } else {
        '"'
    };
    let escape_quote = if quote == '"' { '"' } else { '\'' };
    let mut out = String::with_capacity(value.len() + 2);
    out.push(quote);
    for ch in value.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '\n' => out.push_str("&#10;"),
            '\r' => out.push_str("&#13;"),
            '\t' => out.push_str("&#9;"),
            other if other == escape_quote && escape_quote == '"' => out.push_str("&quot;"),
            other => out.push(other),
        }
    }
    out.push(quote);
    out
}

fn xml_escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            other => out.push(other),
        }
    }
    out
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct XmlElement {
    pub name: String,
    pub attributes: Vec<(String, String)>,
    pub children: Vec<XmlElement>,
    pub text: Option<String>,
}

impl XmlElement {
    pub fn attribute(&self, name: &str) -> Option<&str> {
        self.attributes
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.as_str())
    }
}

pub fn parse_xml(content: &str) -> Result<XmlElement, String> {
    let mut parser = Parser {
        input: content,
        pos: 0,
    };
    parser.skip_misc()?;
    let element = parser.parse_element()?;
    parser.skip_misc()?;
    if parser.pos != parser.input.len() {
        return Err(format!(
            "unexpected trailing content at byte {}",
            parser.pos
        ));
    }
    Ok(element)
}

struct Parser<'a> {
    input: &'a str,
    pos: usize,
}

impl<'a> Parser<'a> {
    fn rest(&self) -> &'a str {
        &self.input[self.pos..]
    }

    fn skip_ws(&mut self) {
        while let Some(ch) = self.rest().chars().next() {
            if !ch.is_ascii_whitespace() {
                break;
            }
            self.pos += ch.len_utf8();
        }
    }

    fn skip_misc(&mut self) -> Result<(), String> {
        loop {
            self.skip_ws();
            if self.rest().starts_with("<?") {
                self.skip_until("?>")?;
            } else if self.rest().starts_with("<!--") {
                self.skip_until("-->")?;
            } else if self.rest().starts_with("<!DOCTYPE") {
                self.skip_until(">")?;
            } else {
                return Ok(());
            }
        }
    }

    fn skip_until(&mut self, marker: &str) -> Result<(), String> {
        let offset = self
            .rest()
            .find(marker)
            .ok_or_else(|| format!("unterminated {marker}"))?;
        self.pos += offset + marker.len();
        Ok(())
    }

    fn parse_name(&mut self) -> Result<String, String> {
        let start = self.pos;
        while let Some(ch) = self.rest().chars().next() {
            let valid = if self.pos == start {
                ch.is_alphabetic() || ch == '_' || ch == ':'
            } else {
                ch.is_alphanumeric() || matches!(ch, '_' | '-' | '.' | ':')
            };
            if !valid {
                break;
            }
            self.pos += ch.len_utf8();
        }
        if self.pos == start {
            return Err(format!("expected XML name at byte {}", self.pos));
        }
        Ok(self.input[start..self.pos].to_owned())
    }

    fn parse_element(&mut self) -> Result<XmlElement, String> {
        if !self.rest().starts_with('<') {
            return Err(format!("expected '<' at byte {}", self.pos));
        }
        self.pos += 1;
        let name = self.parse_name()?;
        let mut attributes = Vec::new();
        loop {
            self.skip_ws();
            if self.rest().starts_with("/>") {
                self.pos += 2;
                return Ok(XmlElement {
                    name,
                    attributes,
                    children: Vec::new(),
                    text: None,
                });
            }
            if self.rest().starts_with('>') {
                self.pos += 1;
                break;
            }
            let attribute_name = self.parse_name()?;
            self.skip_ws();
            if !self.rest().starts_with('=') {
                return Err(format!("expected '=' at byte {}", self.pos));
            }
            self.pos += 1;
            self.skip_ws();
            let quote = self
                .rest()
                .chars()
                .next()
                .filter(|ch| *ch == '"' || *ch == '\'')
                .ok_or_else(|| format!("expected quoted attribute value at byte {}", self.pos))?;
            self.pos += 1;
            let offset = self
                .rest()
                .find(quote)
                .ok_or_else(|| format!("unterminated attribute value at byte {}", self.pos))?;
            let raw = &self.rest()[..offset];
            let value = decode_entities(raw)?;
            self.pos += offset + 1;
            attributes.push((attribute_name, value));
        }
        let mut children = Vec::new();
        let mut text = String::new();
        let mut saw_text = false;
        loop {
            if self.pos >= self.input.len() {
                return Err(format!("unterminated element <{name}>"));
            }
            if self.rest().starts_with("</") {
                self.pos += 2;
                let closing = self.parse_name()?;
                self.skip_ws();
                if !self.rest().starts_with('>') {
                    return Err(format!("expected '>' after </{closing}>"));
                }
                self.pos += 1;
                if closing != name {
                    return Err(format!("mismatched closing tag </{closing}> for <{name}>"));
                }
                break;
            }
            if self.rest().starts_with("<!--") {
                self.skip_until("-->")?;
                continue;
            }
            if self.rest().starts_with("<![CDATA[") {
                self.pos += "<![CDATA[".len();
                let offset = self
                    .rest()
                    .find("]]>")
                    .ok_or_else(|| "unterminated CDATA section".to_owned())?;
                text.push_str(&self.rest()[..offset]);
                self.pos += offset + 3;
                saw_text = true;
                continue;
            }
            if self.rest().starts_with("<?") {
                self.skip_until("?>")?;
                continue;
            }
            if self.rest().starts_with('<') {
                children.push(self.parse_element()?);
                continue;
            }
            let offset = self.rest().find('<').unwrap_or(self.rest().len());
            let raw = &self.rest()[..offset];
            text.push_str(&decode_entities(raw)?);
            self.pos += offset;
            saw_text = true;
        }
        Ok(XmlElement {
            name,
            attributes,
            children,
            text: saw_text.then_some(text),
        })
    }
}

fn decode_entities(text: &str) -> Result<String, String> {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch != '&' {
            out.push(ch);
            continue;
        }
        let mut entity = String::new();
        let mut closed = false;
        for next in chars.by_ref() {
            if next == ';' {
                closed = true;
                break;
            }
            entity.push(next);
        }
        if !closed {
            return Err("unterminated XML entity".to_owned());
        }
        match entity.as_str() {
            "amp" => out.push('&'),
            "lt" => out.push('<'),
            "gt" => out.push('>'),
            "quot" => out.push('"'),
            "apos" => out.push('\''),
            other if other.starts_with("#x") || other.starts_with("#X") => {
                let cp = u32::from_str_radix(&other[2..], 16)
                    .map_err(|_| format!("invalid numeric entity &{other};"))?;
                out.push(char::from_u32(cp).ok_or_else(|| format!("invalid character &{other};"))?);
            }
            other if other.starts_with('#') => {
                let cp = other[1..]
                    .parse::<u32>()
                    .map_err(|_| format!("invalid numeric entity &{other};"))?;
                out.push(char::from_u32(cp).ok_or_else(|| format!("invalid character &{other};"))?);
            }
            other => return Err(format!("unknown XML entity &{other};")),
        }
    }
    Ok(out)
}
