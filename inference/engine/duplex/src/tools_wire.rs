//! Tool wire serialization, deserialization and safe discovery helpers.
use crate::json_fmt::py_json_dumps;
use crate::schema::validate_arguments;
use crate::schema_cast::cast_inner;
use crate::tools::ToolSerializer;
use crate::tools_model::*;
use crate::xml::{encode_string_body, has_xml_illegal_char, parse_xml, quote_attr};
use serde_json::{Map, Value};

pub(crate) fn serialize_xml_call(call: &OpenAIToolCall) -> Result<String, ToolError> {
    let name = &call.function.name;
    if has_xml_illegal_char(name) {
        return Err(ToolError::Validation(format!(
            "function name contains illegal XML control characters: {name:?}"
        )));
    }
    let mut out = format!("<function name={}>", quote_attr(name));
    for (pname, value) in &call.function.arguments {
        if has_xml_illegal_char(pname) {
            return Err(ToolError::Validation(format!(
                "param name contains illegal XML control characters: {pname:?}"
            )));
        }
        let text = match value {
            Value::String(text) => text.clone(),
            other => py_json_dumps(other),
        };
        if has_xml_illegal_char(&text) {
            return Err(ToolError::Validation(format!(
                "value of param '{pname}' contains illegal XML control characters: {text:?}"
            )));
        }
        out.push_str(&format!(
            "<param name={}>{}</param>",
            quote_attr(pname),
            encode_string_body(&text)
        ));
    }
    out.push_str("</function>");
    Ok(out)
}

pub(crate) fn deserialize_xml_call(
    content: &str,
    definition: &OpenAIToolDefinition,
) -> Result<OpenAIToolCall, ToolError> {
    let root = parse_xml(content)
        .map_err(|error| ToolError::Deserialize(format!("tool call is not valid XML: {error}")))?;
    if root.name != "function" {
        return Err(ToolError::Deserialize(format!(
            "tool call root tag must be <function>, got <{}>",
            root.name
        )));
    }
    let name = root.attribute("name").ok_or_else(|| {
        ToolError::Deserialize("<function> is missing the name attribute".to_owned())
    })?;
    if name != definition.function.name {
        return Err(ToolError::Deserialize(format!(
            "tool call name '{name}' does not match definition name '{}'",
            definition.function.name
        )));
    }
    let parameters_value = Value::Object(definition.function.parameters.clone());
    let properties = match definition.function.parameters.get("properties") {
        None => Map::new(),
        Some(Value::Object(entries)) => entries.clone(),
        Some(other) => {
            return Err(ToolError::Deserialize(format!(
                "definition properties must be an object, got {other:?}"
            )))
        }
    };
    let mut arguments = Map::new();
    for param in &root.children {
        if param.name != "param" {
            return Err(ToolError::Deserialize(format!(
                "only <param> is allowed inside <function>, got <{}>",
                param.name
            )));
        }
        let pname = param.attribute("name").ok_or_else(|| {
            ToolError::Deserialize("<param> is missing the name attribute".to_owned())
        })?;
        let property = properties.get(pname).ok_or_else(|| {
            ToolError::Deserialize(format!(
                "<param name='{pname}'> is not among the properties of definition '{name}'"
            ))
        })?;
        let value = cast_inner(
            param.text.as_deref(),
            property,
            &format!("/properties/{pname}"),
            &parameters_value,
            &[],
        )?;
        arguments.insert(pname.to_owned(), value);
    }
    if !definition.function.parameters.is_empty() {
        validate_arguments(&arguments, &parameters_value, name)?;
    }
    Ok(OpenAIToolCall {
        id: String::new(),
        function: OpenAIFunctionCall {
            name: name.to_owned(),
            arguments,
        },
    })
}

pub(crate) fn deserialize_json_call(
    content: &str,
    definition: &OpenAIToolDefinition,
) -> Result<OpenAIToolCall, ToolError> {
    let raw: Value = serde_json::from_str(content)
        .map_err(|error| ToolError::Deserialize(format!("tool call is not valid JSON: {error}")))?;
    let function = OpenAIFunctionCall::from_json(&raw).map_err(|error| {
        ToolError::Deserialize(format!("tool call does not match schema: {error}"))
    })?;
    if function.name != definition.function.name {
        return Err(ToolError::Deserialize(format!(
            "tool call name '{}' does not match definition name '{}'",
            function.name, definition.function.name
        )));
    }
    if !definition.function.parameters.is_empty() {
        validate_arguments(
            &function.arguments,
            &Value::Object(definition.function.parameters.clone()),
            &function.name,
        )?;
    }
    Ok(OpenAIToolCall {
        id: String::new(),
        function,
    })
}

pub fn safe_deserialize_tool_call(
    wire: &str,
    definitions: &[OpenAIToolDefinition],
    serializer: ToolSerializer,
) -> SafeToolCall {
    let mut result = SafeToolCall {
        wire: wire.to_owned(),
        name: None,
        arguments: None,
        error: None,
    };
    if definitions.is_empty() {
        result.error = Some("no tool definition available to deserialize".to_owned());
        return result;
    }
    let definition = match discover_tool_name(wire) {
        Some(target) => match definitions.iter().find(|item| item.function.name == target) {
            Some(definition) => definition,
            None => {
                let mut available: Vec<&str> = definitions
                    .iter()
                    .map(|item| item.function.name.as_str())
                    .collect();
                available.sort_unstable();
                result.name = Some(target.to_owned());
                result.error = Some(format!(
                    "tool '{target}' is not in the provided tool definitions {available:?}"
                ));
                return result;
            }
        },
        None => {
            if definitions.len() > 1 {
                result.error = Some(
                    "tool call wire has no parsable name and multiple tool definitions are available; cannot disambiguate"
                        .to_owned(),
                );
                return result;
            }
            &definitions[0]
        }
    };
    match serializer.deserialize_tool_call(wire, definition) {
        Ok(call) => {
            result.name = Some(call.function.name);
            result.arguments = Some(call.function.arguments);
        }
        Err(error) => {
            let (kind, message) = error.kind_and_message();
            result.error = Some(format!("{kind}: {message}"));
        }
    }
    result
}

pub fn discover_tool_name(wire: &str) -> Option<&str> {
    let mut search = 0;
    while let Some(offset) = wire[search..].find("name=\"") {
        let start = search + offset + "name=\"".len();
        let end = wire[start..].find('"')?;
        if end > 0 {
            return Some(&wire[start..start + end]);
        }
        search = start + end + 1;
    }
    search = 0;
    while let Some(offset) = wire[search..].find("\"name\"") {
        let mut index = search + offset + "\"name\"".len();
        let bytes = wire.as_bytes();
        while index < bytes.len() && bytes[index].is_ascii_whitespace() {
            index += 1;
        }
        if index < bytes.len() && bytes[index] == b':' {
            index += 1;
            while index < bytes.len() && bytes[index].is_ascii_whitespace() {
                index += 1;
            }
            if index < bytes.len() && bytes[index] == b'"' {
                let start = index + 1;
                if let Some(end) = wire[start..].find('"') {
                    if end > 0 {
                        return Some(&wire[start..start + end]);
                    }
                }
            }
        }
        search = search + offset + "\"name\"".len();
    }
    None
}
