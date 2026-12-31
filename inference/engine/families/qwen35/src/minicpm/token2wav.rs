//! MiniCPM-o 5.5 token2wav synthesis component interpretation.

use crate::{Error, invalid};
use magnitude_artifacts::{
    Token2WavDirectories,
    gguf::{Directory, Value},
};
use magnitude_family_contracts::Token2WavDescription;

const ENCODER_ARCHITECTURE: &str = "upsample_encoder_v2";
const FLOW_ARCHITECTURE: &str = "flow_matching";
const HIFT_ARCHITECTURE: &str = "causal_hift";
const PROMPT_ARCHITECTURE: &str = "t2w_prompt_cache";

fn architecture(directory: &Directory) -> Option<&str> {
    directory
        .value("general.architecture")
        .and_then(Value::string)
}

/// Interpret the five token2wav GGUFs of a MiniCPM-o package.
pub fn describe_token2wav(
    components: Token2WavDirectories<'_>,
) -> Result<Box<Token2WavDescription>, Error> {
    let encoder = architecture(components.encoder)
        .ok_or_else(|| invalid("token2wav encoder has no GGUF architecture"))?;
    if encoder != ENCODER_ARCHITECTURE {
        return Err(invalid("token2wav encoder is not an upsample_encoder_v2"));
    }
    let flow = architecture(components.flow)
        .ok_or_else(|| invalid("token2wav flow has no GGUF architecture"))?;
    if flow != FLOW_ARCHITECTURE {
        return Err(invalid("token2wav flow is not a flow_matching estimator"));
    }
    let hift = architecture(components.hift)
        .ok_or_else(|| invalid("token2wav HiFT has no GGUF architecture"))?;
    if hift != HIFT_ARCHITECTURE {
        return Err(invalid("token2wav vocoder is not a causal_hift"));
    }
    let prompt = architecture(components.prompt)
        .ok_or_else(|| invalid("token2wav prompt cache has no GGUF architecture"))?;
    if prompt != PROMPT_ARCHITECTURE {
        return Err(invalid("token2wav prompt cache is not a t2w_prompt_cache"));
    }
    let description = Box::new(Token2WavDescription {
        encoder_architecture: encoder.to_owned(),
        flow_architecture: flow.to_owned(),
        extra_architecture: architecture(components.extra).map(str::to_owned),
        hift_architecture: hift.to_owned(),
        prompt_architecture: prompt.to_owned(),
    });
    description
        .validate()
        .map_err(|error| invalid(error.to_string()))?;
    Ok(description)
}
