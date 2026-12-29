mod common;

use common::weather_tool;
use magnitude_duplex::{
    cast_by_schema, encode_string_body, has_xml_illegal_char, parse_xml, py_json_dumps, quote_attr,
    safe_deserialize_tool_call, OpenAIFunctionCall, OpenAIFunctionDefinition, OpenAIToolCall,
    OpenAIToolDefinition, ToolSerializer, GUIDELINES_MINI_CPM4_XML, GUIDELINES_OPENAI_JSON,
    PREAMBLE,
};
use serde_json::{json, Map, Value};

fn metadata_definition() -> OpenAIToolDefinition {
    let value = json!({
        "type": "function",
        "function": {
            "name": "search",
            "description": "Search docs",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer"},
                    "flags": {"type": "object"}
                },
                "required": ["query"]
            }
        }
    });
    OpenAIToolDefinition::from_json(&value).unwrap()
}

fn call(name: &str, arguments: Value) -> OpenAIToolCall {
    OpenAIToolCall {
        id: String::new(),
        function: OpenAIFunctionCall {
            name: name.to_owned(),
            arguments: arguments.as_object().cloned().unwrap_or_default(),
        },
    }
}

#[test]
fn system_block_matches_reference_text() {
    let tool = weather_tool();
    let block = ToolSerializer::MiniCpm4Xml
        .render_tool_system_block(std::slice::from_ref(&tool), true)
        .unwrap();
    assert_eq!(block.preamble, PREAMBLE);
    assert_eq!(block.guidelines, GUIDELINES_MINI_CPM4_XML);
    assert_eq!(
        block.definitions,
        "<tools>\n[{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Get weather\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}}}]\n</tools>\n"
    );
    let json_block = ToolSerializer::OpenAiJson
        .render_tool_system_block(std::slice::from_ref(&tool), true)
        .unwrap();
    assert_eq!(json_block.guidelines, GUIDELINES_OPENAI_JSON);
    assert_eq!(json_block.definitions, block.definitions);
}

#[test]
fn xml_tool_call_round_trips_complex_values() {
    let definition = metadata_definition();
    let original = call(
        "search",
        json!({
            "query": "line1\nline2 <&> ]]>",
            "limit": 5,
            "flags": {"strict": true, "tags": ["a", "b"]}
        }),
    );
    let wire = ToolSerializer::MiniCpm4Xml
        .serialize_tool_call(&original, Some(&definition), true)
        .unwrap();
    assert!(wire.starts_with("<function name=\"search\">"));
    assert!(
        wire.contains("<![CDATA[line1\nline2 <&> ]]>]]>")
            || wire.contains("&#13;")
            || wire.contains("&lt;")
    );
    let parsed = ToolSerializer::MiniCpm4Xml
        .deserialize_tool_call(&wire, &definition)
        .unwrap();
    assert_eq!(parsed.function, original.function);
    let safe = safe_deserialize_tool_call(
        &wire,
        std::slice::from_ref(&definition),
        ToolSerializer::MiniCpm4Xml,
    );
    assert_eq!(safe.name.as_deref(), Some("search"));
    assert_eq!(safe.arguments, Some(original.function.arguments.clone()));
    assert_eq!(safe.error, None);
}

#[test]
fn xml_call_uses_cdata_and_attributes_like_python() {
    let definition = weather_tool();
    let paris = call("get_weather", json!({"city": "Paris"}));
    let wire = ToolSerializer::MiniCpm4Xml
        .serialize_tool_call(&paris, Some(&definition), true)
        .unwrap();
    assert_eq!(
        wire,
        "<function name=\"get_weather\"><param name=\"city\">Paris</param></function>"
    );
    let multiline = call("get_weather", json!({"city": "a\nb <&"}));
    let wire = ToolSerializer::MiniCpm4Xml
        .serialize_tool_call(&multiline, Some(&definition), true)
        .unwrap();
    assert!(wire.contains("<![CDATA[a\nb <&]]>"));
    let parsed = ToolSerializer::MiniCpm4Xml
        .deserialize_tool_call(&wire, &definition)
        .unwrap();
    assert_eq!(parsed.function.arguments["city"], "a\nb <&");
    assert_eq!(quote_attr("a\"b"), "'a\"b'");
    assert_eq!(quote_attr("a\"b'c"), "\"a&quot;b'c\"");
    assert_eq!(quote_attr("a\nb"), "\"a&#10;b\"");
    assert_eq!(encode_string_body("a\r]]>"), "a&#13;]]&gt;");
    assert!(has_xml_illegal_char("a\u{0001}"));
    assert!(!has_xml_illegal_char("ok\t\n"));
}

#[test]
fn xml_tool_call_rejects_bad_payloads() {
    let definition = metadata_definition();
    let invalid_argument = call("search", json!({}));
    let err = ToolSerializer::MiniCpm4Xml
        .serialize_tool_call(&invalid_argument, Some(&definition), true)
        .unwrap_err();
    assert!(err.to_string().contains("do not match"));
    let illegal = call("search", json!({"query": "bad\u{0001}"}));
    assert!(ToolSerializer::MiniCpm4Xml
        .serialize_tool_call(&illegal, Some(&definition), false)
        .is_err());
    for bad in [
        "<function name=\"search\"><param name=\"unknown\">x</param></function>",
        "<function name=\"search\"><other>x</other></function>",
        "<function name=\"other\"></function>",
        "<tool name=\"search\"></tool>",
        "<function name=\"search\">",
    ] {
        assert!(ToolSerializer::MiniCpm4Xml
            .deserialize_tool_call(bad, &definition)
            .is_err());
    }
}

#[test]
fn openai_json_call_round_trips() {
    let definition = weather_tool();
    let original = call("get_weather", json!({"city": "Paris"}));
    let wire = ToolSerializer::OpenAiJson
        .serialize_tool_call(&original, Some(&definition), true)
        .unwrap();
    assert_eq!(
        wire,
        "{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}"
    );
    let parsed = ToolSerializer::OpenAiJson
        .deserialize_tool_call(&wire, &definition)
        .unwrap();
    assert_eq!(parsed.function, original.function);
    assert!(ToolSerializer::OpenAiJson
        .deserialize_tool_call("{\"name\":\"other\",\"arguments\":{}}", &definition)
        .is_err());
}

#[test]
fn definitions_round_trip_through_json() {
    let tools = vec![weather_tool(), metadata_definition()];
    let content = ToolSerializer::MiniCpm4Xml
        .serialize_tool_definitions(&tools, true)
        .unwrap();
    let decoded = ToolSerializer::MiniCpm4Xml
        .deserialize_tool_definitions(&content)
        .unwrap();
    assert_eq!(decoded, tools);
    assert_eq!(
        ToolSerializer::from_name("minicpm4_xml").unwrap().name(),
        "minicpm4_xml"
    );
    assert!(ToolSerializer::from_name("unknown").is_none());
    assert!(ToolSerializer::MiniCpm4Xml
        .serialize_tool_definitions(
            &[OpenAIToolDefinition::from_json(&json!({
                "type": "function",
                "function": {"name": "bad", "parameters": {"type": "object", "properties": {"x": {}}}}
            })).unwrap()],
            true
        )
        .is_err());
}

#[test]
fn safe_deserialization_reports_errors_as_values() {
    let safe = safe_deserialize_tool_call("", &[], ToolSerializer::MiniCpm4Xml);
    assert!(safe
        .error
        .as_deref()
        .unwrap()
        .contains("no tool definition"));
    let definitions = vec![weather_tool(), metadata_definition()];
    let unknown = safe_deserialize_tool_call(
        "<function name=\"missing\"></function>",
        &definitions,
        ToolSerializer::MiniCpm4Xml,
    );
    assert_eq!(unknown.name.as_deref(), Some("missing"));
    assert!(unknown.error.as_deref().unwrap().contains("not in"));
    let ambiguous = safe_deserialize_tool_call("bad", &definitions, ToolSerializer::MiniCpm4Xml);
    assert!(ambiguous.error.as_deref().unwrap().contains("multiple"));
    let invalid = safe_deserialize_tool_call(
        "<function name=\"get_weather\"></function>",
        std::slice::from_ref(&definitions[0]),
        ToolSerializer::MiniCpm4Xml,
    );
    assert!(invalid
        .error
        .as_deref()
        .unwrap()
        .contains("ToolValidationError"));
    let broken = safe_deserialize_tool_call(
        "<function name=\"get_weather\">",
        std::slice::from_ref(&definitions[0]),
        ToolSerializer::MiniCpm4Xml,
    );
    assert!(broken
        .error
        .as_deref()
        .unwrap()
        .contains("ToolDeserializeError"));
}

#[test]
fn schema_casting_and_validation_follow_declared_types() {
    let cases = [
        (Some("text"), json!({"type": "string"}), json!("text")),
        (Some("true"), json!({"type": "boolean"}), json!(true)),
        (Some("-42"), json!({"type": "integer"}), json!(-42)),
        (Some("1.5"), json!({"type": "number"}), json!(1.5)),
        (Some("[1, 2]"), json!({"type": "array"}), json!([1, 2])),
        (
            Some("{\"a\": 1}"),
            json!({"type": "object"}),
            json!({"a": 1}),
        ),
        (
            Some("null"),
            json!({"type": ["string", "null"]}),
            Value::Null,
        ),
        (None, json!({"type": ["string", "null"]}), Value::Null),
        (None, json!({"type": "string"}), json!("")),
        (
            Some("42"),
            json!({"anyOf": [{"type": "boolean"}, {"type": "integer"}]}),
            json!(42),
        ),
    ];
    for (text, schema, expected) in cases {
        assert_eq!(cast_by_schema(text, &schema).unwrap(), expected);
    }
    assert!(cast_by_schema(Some("nope"), &json!({"type": "integer"})).is_err());
    assert!(cast_by_schema(Some("x"), &json!({"type": "boolean"})).is_err());
    assert!(cast_by_schema(None, &json!({"type": "integer"})).is_err());
    let definition = OpenAIToolDefinition::from_json(&json!({
        "type": "function",
        "function": {
            "name": "by_ref",
            "parameters": {
                "type": "object",
                "properties": {"n": {"$ref": "#/definitions/num"}},
                "definitions": {"num": {"type": "integer"}},
                "required": ["n"]
            }
        }
    }))
    .unwrap();
    let call = ToolSerializer::MiniCpm4Xml
        .deserialize_tool_call(
            "<function name=\"by_ref\"><param name=\"n\">7</param></function>",
            &definition,
        )
        .unwrap();
    assert_eq!(call.function.arguments["n"], json!(7));
}

#[test]
fn xml_parser_and_json_formatter_handle_entities() {
    let element = parse_xml("<a x=\"1 &amp; 2\"><b><![CDATA[hi <there>]]></b>tail</a>").unwrap();
    assert_eq!(element.attribute("x"), Some("1 & 2"));
    assert_eq!(element.children[0].text.as_deref(), Some("hi <there>"));
    assert_eq!(element.text.as_deref(), Some("tail"));
    assert_eq!(
        py_json_dumps(&json!({"a": [1, true, null, "x\ny"]})),
        "{\"a\": [1, true, null, \"x\\ny\"]}"
    );
    let function = OpenAIFunctionDefinition {
        name: "f".to_owned(),
        description: None,
        parameters: Map::new(),
        strict: Some(true),
    };
    assert_eq!(
        function.to_json(),
        json!({"name": "f", "parameters": {}, "strict": true})
    );
}
