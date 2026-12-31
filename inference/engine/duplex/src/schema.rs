//! JSON-Schema validation and completeness checks for tool parameters.
use crate::tools::ToolError;
use serde_json::{Map, Value};

pub(crate) fn validate_parameters_schema(
    parameters: &Value,
    tool_name: &str,
) -> Result<(), ToolError> {
    jsonschema::options()
        .should_validate_formats(false)
        .build(parameters)
        .map(|_| ())
        .map_err(|error| {
            ToolError::Validation(format!(
                "parameters of tool '{tool_name}' is not a valid JSON Schema: {error}"
            ))
        })
}

pub(crate) fn validate_arguments(
    arguments: &Map<String, Value>,
    parameters: &Value,
    tool_name: &str,
) -> Result<(), ToolError> {
    let validator = jsonschema::options()
        .should_validate_formats(false)
        .build(parameters)
        .map_err(|error| {
            ToolError::Validation(format!(
                "parameters of tool '{tool_name}' is not a valid JSON Schema: {error}"
            ))
        })?;
    if let Err(error) = validator.validate(&Value::Object(arguments.clone())) {
        return Err(ToolError::Validation(format!(
            "arguments of tool '{tool_name}' do not match its parameters: {error}"
        )));
    }
    Ok(())
}

pub(crate) fn validate_definition_completeness(
    parameters: &Value,
    tool_name: &str,
) -> Result<(), ToolError> {
    let empty = parameters.as_object().is_some_and(Map::is_empty);
    if empty || parameters.is_null() {
        return Ok(());
    }
    walk_check_type(parameters, parameters, tool_name, "", &[])
}

fn walk_check_type(
    node: &Value,
    root_schema: &Value,
    tool_name: &str,
    path: &str,
    seen_refs: &[String],
) -> Result<(), ToolError> {
    let map = node.as_object().ok_or_else(|| {
        ToolError::Validation(format!(
            "schema node '{}' of tool '{tool_name}' is not an object, cannot validate type",
            display_path(path)
        ))
    })?;
    if let Some(reference_value) = map.get("$ref") {
        let reference = reference_value.as_str().ok_or_else(|| {
            ToolError::Validation(format!(
                "$ref at '{}' must be a string, got {}",
                display_path(path),
                json_type(reference_value)
            ))
        })?;
        if seen_refs.iter().any(|seen| seen == reference) {
            let chain = seen_refs.join(" -> ");
            return Err(ToolError::Validation(format!(
                "schema node '{}' of tool '{tool_name}' has circular $ref: {chain} -> {reference}",
                display_path(path)
            )));
        }
        let resolved =
            resolve_local_ref(root_schema, reference, path).map_err(ToolError::Validation)?;
        if !resolved.is_object() {
            return Err(ToolError::Validation(format!(
                "$ref '{reference}' at '{}' does not point to a schema object",
                display_path(path)
            )));
        }
        let mut next = seen_refs.to_vec();
        next.push(reference.to_owned());
        return walk_check_type(resolved, root_schema, tool_name, path, &next);
    }
    let has_type = map.contains_key("type");
    let has_combinator = map.contains_key("anyOf") || map.contains_key("oneOf");
    if !has_type && !has_combinator {
        return Err(ToolError::Validation(format!(
            "schema node '{}' of tool '{tool_name}' is missing a `type` hint (and anyOf/oneOf); schema-guided deserialization requires every property to declare type.",
            display_path(path)
        )));
    }
    if has_combinator {
        for key in ["anyOf", "oneOf"] {
            let Some(subs_value) = map.get(key) else {
                continue;
            };
            let subs = subs_value.as_array().ok_or_else(|| {
                ToolError::Validation(format!(
                    "'{path}/{key}' of tool '{tool_name}' must be a non-empty list"
                ))
            })?;
            if subs.is_empty() {
                return Err(ToolError::Validation(format!(
                    "'{path}/{key}' of tool '{tool_name}' must be a non-empty list"
                )));
            }
            for (index, sub) in subs.iter().enumerate() {
                walk_check_type(
                    sub,
                    root_schema,
                    tool_name,
                    &format!("{path}/{key}/{index}"),
                    seen_refs,
                )?;
            }
        }
    }
    if has_type {
        let types = declared_types(map, path, tool_name)?;
        if types.contains(&"object") {
            if let Some(properties_value) = map.get("properties") {
                let properties = properties_value.as_object().ok_or_else(|| {
                    ToolError::Validation(format!(
                        "'{path}/properties' of tool '{tool_name}' must be an object"
                    ))
                })?;
                for (key, sub) in properties {
                    walk_check_type(
                        sub,
                        root_schema,
                        tool_name,
                        &format!("{path}/properties/{key}"),
                        seen_refs,
                    )?;
                }
            }
        }
        if types.contains(&"array") {
            if let Some(items) = map.get("items") {
                if let Some(list) = items.as_array() {
                    for (index, sub) in list.iter().enumerate() {
                        walk_check_type(
                            sub,
                            root_schema,
                            tool_name,
                            &format!("{path}/items/{index}"),
                            seen_refs,
                        )?;
                    }
                } else {
                    walk_check_type(
                        items,
                        root_schema,
                        tool_name,
                        &format!("{path}/items"),
                        seen_refs,
                    )?;
                }
            }
        }
    }
    Ok(())
}

fn declared_types<'a>(
    map: &'a Map<String, Value>,
    path: &str,
    tool_name: &str,
) -> Result<Vec<&'a str>, ToolError> {
    match map.get("type") {
        Some(Value::String(value)) => Ok(vec![value.as_str()]),
        Some(Value::Array(values)) => values
            .iter()
            .map(|value| value.as_str())
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| {
                ToolError::Validation(format!(
                    "schema node '{}' of tool '{tool_name}' has non-string type entries",
                    display_path(path)
                ))
            }),
        _ => Err(ToolError::Validation(format!(
            "schema node '{}' of tool '{tool_name}' has an invalid `type`",
            display_path(path)
        ))),
    }
}

pub(crate) fn resolve_local_ref<'a>(
    root: &'a Value,
    reference: &str,
    path: &str,
) -> Result<&'a Value, String> {
    if !reference.starts_with("#/") {
        return Err(format!(
            "$ref at '{}' only supports local JSON Pointer, got '{reference}'",
            display_path(path)
        ));
    }
    let mut node = root;
    for raw_part in reference[2..].split('/') {
        let part = raw_part.replace("~1", "/").replace("~0", "~");
        node = node
            .as_object()
            .and_then(|map| map.get(&part))
            .ok_or_else(|| {
                format!(
                    "cannot resolve $ref '{reference}' at '{}'",
                    display_path(path)
                )
            })?;
    }
    Ok(node)
}

pub(crate) fn display_path(path: &str) -> &str {
    if path.is_empty() {
        "/"
    } else {
        path
    }
}

pub(crate) fn json_type(value: &Value) -> &'static str {
    match value {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(_) => "number",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}
