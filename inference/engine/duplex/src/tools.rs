//! OpenAI schema <-> MiniCPM4 XML / OpenAI JSON serializers.
use crate::json_fmt::py_json_dumps;
use crate::schema::{
    validate_arguments, validate_definition_completeness, validate_parameters_schema,
};
use crate::tools_wire::{deserialize_json_call, deserialize_xml_call, serialize_xml_call};
use serde_json::Value;

pub use crate::tools_model::*;
pub use crate::tools_wire::{discover_tool_name, safe_deserialize_tool_call};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToolSerializer {
    MiniCpm4Xml,
    OpenAiJson,
}

impl ToolSerializer {
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "minicpm4_xml" => Some(Self::MiniCpm4Xml),
            "openai_json" => Some(Self::OpenAiJson),
            _ => None,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::MiniCpm4Xml => "minicpm4_xml",
            Self::OpenAiJson => "openai_json",
        }
    }

    pub fn guidelines(self) -> &'static str {
        match self {
            Self::MiniCpm4Xml => GUIDELINES_MINI_CPM4_XML,
            Self::OpenAiJson => GUIDELINES_OPENAI_JSON,
        }
    }

    pub fn render_tool_system_block(
        self,
        tools: &[OpenAIToolDefinition],
        validate: bool,
    ) -> Result<ToolSystemBlock, ToolError> {
        let definitions = self.serialize_tool_definitions(tools, validate)?;
        Ok(ToolSystemBlock {
            preamble: PREAMBLE.to_owned(),
            definitions: format!("<tools>\n{definitions}\n</tools>\n"),
            guidelines: self.guidelines().to_owned(),
        })
    }

    pub fn serialize_tool_definitions(
        self,
        tools: &[OpenAIToolDefinition],
        validate: bool,
    ) -> Result<String, ToolError> {
        if validate {
            for tool in tools {
                let parameters = Value::Object(tool.function.parameters.clone());
                validate_parameters_schema(&parameters, &tool.function.name)?;
                validate_definition_completeness(&parameters, &tool.function.name)?;
            }
        }
        let array = Value::Array(tools.iter().map(OpenAIToolDefinition::to_json).collect());
        Ok(py_json_dumps(&array))
    }

    pub fn deserialize_tool_definitions(
        self,
        content: &str,
    ) -> Result<Vec<OpenAIToolDefinition>, ToolError> {
        let raw: Value = serde_json::from_str(content).map_err(|error| {
            ToolError::Deserialize(format!("tool definitions is not valid JSON: {error}"))
        })?;
        let items = raw.as_array().ok_or_else(|| {
            ToolError::Deserialize("tool definitions top level must be a JSON array".to_owned())
        })?;
        items
            .iter()
            .map(OpenAIToolDefinition::from_json)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| {
                ToolError::Deserialize(format!(
                    "tool definition element does not match schema: {error}"
                ))
            })
    }

    pub fn serialize_tool_call(
        self,
        call: &OpenAIToolCall,
        definition: Option<&OpenAIToolDefinition>,
        validate: bool,
    ) -> Result<String, ToolError> {
        if validate {
            if let Some(definition) = definition {
                validate_arguments(
                    &call.function.arguments,
                    &Value::Object(definition.function.parameters.clone()),
                    &call.function.name,
                )?;
            }
        }
        match self {
            Self::MiniCpm4Xml => serialize_xml_call(call),
            Self::OpenAiJson => serde_json::to_string(&call.function.to_json())
                .map_err(|error| ToolError::Validation(format!("tool call JSON failed: {error}"))),
        }
    }

    pub fn deserialize_tool_call(
        self,
        content: &str,
        definition: &OpenAIToolDefinition,
    ) -> Result<OpenAIToolCall, ToolError> {
        match self {
            Self::MiniCpm4Xml => deserialize_xml_call(content, definition),
            Self::OpenAiJson => deserialize_json_call(content, definition),
        }
    }
}
