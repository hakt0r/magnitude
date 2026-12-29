//! OpenAI tool definition/call records and tool errors.
use serde_json::{Map, Value};
use std::fmt;

pub const PREAMBLE: &str =
    "You are provided with function signatures within <tools></tools> XML tags:\n";
pub const GUIDELINES_MINI_CPM4_XML: &str = "\nTool usage guidelines:\n- You may call zero or more functions. If no function calls are needed, just answer normally and do not include any <function ... </function>.\n- When calling a function, return an XML object within <function ... </function> using:\n<function name=\"function-name\"><param name=\"param-name\">param-value</param></function>\n- param-value may be multi-line. If it contains <, & or newline characters, wrap it in a CDATA block: <param name=\"param-name\"><![CDATA[...multi-line value...]]></param>";
pub const GUIDELINES_OPENAI_JSON: &str = "\nTool usage guidelines:\n- You may call zero or more functions. If no function calls are needed, just answer normally.\n- When calling a function, respond with a JSON object containing \"name\" and \"arguments\" fields.";

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ToolError {
    Validation(String),
    Deserialize(String),
}

impl fmt::Display for ToolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Validation(message) => write!(f, "{message}"),
            Self::Deserialize(message) => write!(f, "{message}"),
        }
    }
}

impl std::error::Error for ToolError {}

impl ToolError {
    pub(crate) fn kind_and_message(&self) -> (&'static str, &str) {
        match self {
            Self::Validation(message) => ("ToolValidationError", message),
            Self::Deserialize(message) => ("ToolDeserializeError", message),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct OpenAIFunctionDefinition {
    pub name: String,
    pub description: Option<String>,
    pub parameters: Map<String, Value>,
    pub strict: Option<bool>,
}

impl OpenAIFunctionDefinition {
    pub fn to_json(&self) -> Value {
        let mut entries = Map::new();
        entries.insert("name".to_owned(), Value::String(self.name.clone()));
        if let Some(description) = &self.description {
            entries.insert("description".to_owned(), Value::String(description.clone()));
        }
        entries.insert(
            "parameters".to_owned(),
            Value::Object(self.parameters.clone()),
        );
        if let Some(strict) = self.strict {
            entries.insert("strict".to_owned(), Value::Bool(strict));
        }
        Value::Object(entries)
    }

    pub fn from_json(value: &Value) -> Result<Self, ToolError> {
        let map = value.as_object().ok_or_else(|| {
            ToolError::Deserialize("tool definition function must be a JSON object".to_owned())
        })?;
        reject_unknown_keys(map, &["name", "description", "parameters", "strict"])?;
        let name = map
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| ToolError::Deserialize("function.name must be a string".to_owned()))?
            .to_owned();
        let description = match map.get("description") {
            None | Some(Value::Null) => None,
            Some(Value::String(text)) => Some(text.clone()),
            Some(other) => {
                return Err(ToolError::Deserialize(format!(
                    "function.description must be a string or null, got {other:?}"
                )))
            }
        };
        let parameters = match map.get("parameters") {
            None => Map::new(),
            Some(Value::Object(entries)) => entries.clone(),
            Some(other) => {
                return Err(ToolError::Deserialize(format!(
                    "function.parameters must be an object, got {other:?}"
                )))
            }
        };
        let strict = match map.get("strict") {
            None | Some(Value::Null) => None,
            Some(Value::Bool(value)) => Some(*value),
            Some(other) => {
                return Err(ToolError::Deserialize(format!(
                    "function.strict must be a boolean or null, got {other:?}"
                )))
            }
        };
        Ok(Self {
            name,
            description,
            parameters,
            strict,
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct OpenAIToolDefinition {
    pub function: OpenAIFunctionDefinition,
}

impl OpenAIToolDefinition {
    pub fn to_json(&self) -> Value {
        let mut entries = Map::new();
        entries.insert("type".to_owned(), Value::String("function".to_owned()));
        entries.insert("function".to_owned(), self.function.to_json());
        Value::Object(entries)
    }

    pub fn from_json(value: &Value) -> Result<Self, ToolError> {
        let map = value.as_object().ok_or_else(|| {
            ToolError::Deserialize("tool definition must be a JSON object".to_owned())
        })?;
        reject_unknown_keys(map, &["type", "function"])?;
        match map.get("type") {
            None => {}
            Some(Value::String(kind)) if kind == "function" => {}
            Some(other) => {
                return Err(ToolError::Deserialize(format!(
                    "tool definition type must be \"function\", got {other:?}"
                )))
            }
        }
        let function = map.get("function").ok_or_else(|| {
            ToolError::Deserialize("tool definition is missing function".to_owned())
        })?;
        Ok(Self {
            function: OpenAIFunctionDefinition::from_json(function)?,
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct OpenAIFunctionCall {
    pub name: String,
    pub arguments: Map<String, Value>,
}

impl OpenAIFunctionCall {
    pub fn to_json(&self) -> Value {
        let mut entries = Map::new();
        entries.insert("name".to_owned(), Value::String(self.name.clone()));
        entries.insert(
            "arguments".to_owned(),
            Value::Object(self.arguments.clone()),
        );
        Value::Object(entries)
    }

    pub fn from_json(value: &Value) -> Result<Self, ToolError> {
        let map = value.as_object().ok_or_else(|| {
            ToolError::Deserialize("tool call top level must be a JSON object".to_owned())
        })?;
        reject_unknown_keys(map, &["name", "arguments"])?;
        let name = map
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                ToolError::Deserialize("function call name must be a string".to_owned())
            })?
            .to_owned();
        let arguments = match map.get("arguments") {
            None => Map::new(),
            Some(Value::Object(entries)) => entries.clone(),
            Some(other) => {
                return Err(ToolError::Deserialize(format!(
                    "function call arguments must be an object, got {other:?}"
                )))
            }
        };
        Ok(Self { name, arguments })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct OpenAIToolCall {
    pub id: String,
    pub function: OpenAIFunctionCall,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolSystemBlock {
    pub preamble: String,
    pub definitions: String,
    pub guidelines: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SafeToolCall {
    pub wire: String,
    pub name: Option<String>,
    pub arguments: Option<Map<String, Value>>,
    pub error: Option<String>,
}

pub(crate) fn reject_unknown_keys(
    map: &Map<String, Value>,
    allowed: &[&str],
) -> Result<(), ToolError> {
    if let Some(key) = map.keys().find(|key| !allowed.contains(&key.as_str())) {
        return Err(ToolError::Deserialize(format!(
            "extra field '{key}' is not allowed"
        )));
    }
    Ok(())
}
