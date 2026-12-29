//! JSON-Schema-guided value casting for tool XML parameters.
use crate::schema::{display_path, json_type, resolve_local_ref};
use crate::tools::ToolError;
use serde_json::Value;

pub fn cast_by_schema(text: Option<&str>, schema: &Value) -> Result<Value, ToolError> {
    cast_inner(text, schema, "", schema, &[])
}

pub(crate) fn cast_inner(
    text: Option<&str>,
    schema: &Value,
    path: &str,
    root_schema: &Value,
    seen_refs: &[String],
) -> Result<Value, ToolError> {
    let map = schema.as_object().ok_or_else(|| {
        ToolError::Deserialize(format!(
            "schema at '{}' is not an object",
            display_path(path)
        ))
    })?;
    if let Some(reference_value) = map.get("$ref") {
        let reference = reference_value.as_str().ok_or_else(|| {
            ToolError::Deserialize(format!(
                "$ref at '{}' must be a string, got {}",
                display_path(path),
                json_type(reference_value)
            ))
        })?;
        if seen_refs.iter().any(|seen| seen == reference) {
            let chain = seen_refs.join(" -> ");
            return Err(ToolError::Deserialize(format!(
                "circular $ref at '{}': {chain} -> {reference}",
                display_path(path)
            )));
        }
        let resolved =
            resolve_local_ref(root_schema, reference, path).map_err(ToolError::Deserialize)?;
        let mut next = seen_refs.to_vec();
        next.push(reference.to_owned());
        return cast_inner(text, resolved, path, root_schema, &next);
    }
    if map.contains_key("anyOf") || map.contains_key("oneOf") {
        let subs: Vec<Value> = map
            .get("anyOf")
            .and_then(Value::as_array)
            .filter(|items| !items.is_empty())
            .or_else(|| {
                map.get("oneOf")
                    .and_then(Value::as_array)
                    .filter(|items| !items.is_empty())
            })
            .cloned()
            .unwrap_or_default();
        let mut last_error = None;
        for (index, sub) in subs.iter().enumerate() {
            match cast_inner(
                text,
                sub,
                &format!("{path}/anyOf/{index}"),
                root_schema,
                seen_refs,
            ) {
                Ok(value) => return Ok(value),
                Err(error) => last_error = Some(error),
            }
        }
        return Err(ToolError::Deserialize(format!(
            "all anyOf/oneOf branches failed to cast at '{}'; last error: {}",
            display_path(path),
            last_error
                .map(|error| error.to_string())
                .unwrap_or_default()
        )));
    }
    let type_value = map.get("type").ok_or_else(|| {
        ToolError::Deserialize(format!(
            "missing type at '{}', cannot cast",
            display_path(path)
        ))
    })?;
    let types: Vec<&str> = match type_value {
        Value::String(value) => vec![value.as_str()],
        Value::Array(values) => values
            .iter()
            .map(Value::as_str)
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| {
                ToolError::Deserialize(format!(
                    "invalid type list at '{}', cannot cast",
                    display_path(path)
                ))
            })?,
        _ => {
            return Err(ToolError::Deserialize(format!(
                "invalid type at '{}', cannot cast",
                display_path(path)
            )))
        }
    };
    if text.is_none() {
        if types.contains(&"null") {
            return Ok(Value::Null);
        }
        if types.contains(&"string") {
            return Ok(Value::String(String::new()));
        }
        return Err(ToolError::Deserialize(format!(
            "value at '{}' is an empty element, but type={types:?} allows neither null nor string",
            display_path(path)
        )));
    }
    let text = text.unwrap_or_default();
    if text == "null" && types.contains(&"null") {
        return Ok(Value::Null);
    }
    let mut last_error = None;
    for declared in &types {
        match cast_single_type(text, declared, path) {
            Ok(value) => return Ok(value),
            Err(error) => last_error = Some(error),
        }
    }
    Err(ToolError::Deserialize(format!(
        "value {text:?} at '{}' cannot be cast to any allowed type {types:?}; last error: {}",
        display_path(path),
        last_error.unwrap_or_default()
    )))
}

fn cast_single_type(text: &str, declared: &str, path: &str) -> Result<Value, String> {
    match declared {
        "null" => {
            if text == "null" {
                Ok(Value::Null)
            } else {
                Err(format!("'{path}' expected null but got body={text:?}"))
            }
        }
        "string" => Ok(Value::String(text.to_owned())),
        "boolean" => match text {
            "true" => Ok(Value::Bool(true)),
            "false" => Ok(Value::Bool(false)),
            _ => Err(format!(
                "'{path}' expected boolean; only 'true'/'false' literals are accepted, got {text:?}"
            )),
        },
        "integer" => {
            let trimmed = text.trim();
            let number = trimmed
                .parse::<i64>()
                .map(serde_json::Number::from)
                .or_else(|_| trimmed.parse::<u64>().map(serde_json::Number::from))
                .map_err(|error| format!("'{path}' expected integer, got {text:?}: {error}"))?;
            Ok(Value::Number(number))
        }
        "number" => {
            let value: Value = serde_json::from_str(text.trim())
                .map_err(|error| format!("'{path}' expected number, got {text:?}: {error}"))?;
            match value {
                Value::Number(_) => Ok(value),
                other => Err(format!("'{path}' expected number, got {other:?}")),
            }
        }
        "array" => {
            let value: Value = serde_json::from_str(text.trim()).map_err(|error| {
                format!("'{path}' expected array, body is not valid JSON: {error}")
            })?;
            match value {
                Value::Array(_) => Ok(value),
                other => Err(format!("'{path}' expected array, got {other:?}")),
            }
        }
        "object" => {
            let value: Value = serde_json::from_str(text.trim()).map_err(|error| {
                format!("'{path}' expected object, body is not valid JSON: {error}")
            })?;
            match value {
                Value::Object(_) => Ok(value),
                other => Err(format!("'{path}' expected object, got {other:?}")),
            }
        }
        other => Err(format!("invalid JSON Schema type at '{path}': {other:?}")),
    }
}
