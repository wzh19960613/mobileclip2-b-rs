//! Official Apple checkpoint key mapping.

#[cfg(feature = "text")]
use crate::{Error, Result};

#[cfg(feature = "text")]
pub(super) fn text_target_keys() -> Vec<String> {
    let mut keys = vec![
        "token_embedding.weight".to_string(),
        "positional_embedding".to_string(),
        "ln_post.weight".to_string(),
        "ln_post.bias".to_string(),
        "text_projection".to_string(),
    ];
    for layer in 0..crate::config::NUM_LAYERS {
        let prefix = format!("transformer.resblocks.{layer}");
        for suffix in [
            "ln_1.weight",
            "ln_1.bias",
            "attn.in_proj.weight",
            "attn.in_proj.bias",
            "attn.out_proj.weight",
            "attn.out_proj.bias",
            "ln_2.weight",
            "ln_2.bias",
            "mlp.c_fc.weight",
            "mlp.c_fc.bias",
            "mlp.c_proj.weight",
            "mlp.c_proj.bias",
        ] {
            keys.push(format!("{prefix}.{suffix}"));
        }
    }
    keys
}

#[cfg(feature = "text")]
pub(super) fn text_source_key(target_key: &str) -> Result<String> {
    let direct = [
        (
            "token_embedding.weight",
            "text_encoder.embedding_layer.weight",
        ),
        (
            "positional_embedding",
            "text_encoder.positional_embedding.pos_embed.pos_embed",
        ),
        ("ln_post.weight", "text_encoder.final_layer_norm.weight"),
        ("ln_post.bias", "text_encoder.final_layer_norm.bias"),
        ("text_projection", "text_encoder.projection_layer"),
    ];
    for (target, source) in direct {
        if target_key == target {
            return Ok(source.to_string());
        }
    }

    let parts = target_key.split('.').collect::<Vec<_>>();
    if parts.len() < 5 || parts[0] != "transformer" || parts[1] != "resblocks" {
        return Err(Error::MissingWeight(format!(
            "cannot map text target key {target_key}"
        )));
    }
    let layer = parts[2];
    let suffix = parts[3..].join(".");
    let source_suffix = match suffix.as_str() {
        "ln_1.weight" => "pre_norm_mha.0.weight",
        "ln_1.bias" => "pre_norm_mha.0.bias",
        "attn.in_proj.weight" => "pre_norm_mha.1.qkv_proj.weight",
        "attn.in_proj.bias" => "pre_norm_mha.1.qkv_proj.bias",
        "attn.out_proj.weight" => "pre_norm_mha.1.out_proj.weight",
        "attn.out_proj.bias" => "pre_norm_mha.1.out_proj.bias",
        "ln_2.weight" => "pre_norm_ffn.0.weight",
        "ln_2.bias" => "pre_norm_ffn.0.bias",
        "mlp.c_fc.weight" => "pre_norm_ffn.1.weight",
        "mlp.c_fc.bias" => "pre_norm_ffn.1.bias",
        "mlp.c_proj.weight" => "pre_norm_ffn.4.weight",
        "mlp.c_proj.bias" => "pre_norm_ffn.4.bias",
        _ => {
            return Err(Error::MissingWeight(format!(
                "cannot map text suffix {suffix}"
            )));
        }
    };
    Ok(format!("text_encoder.transformer.{layer}.{source_suffix}"))
}

#[cfg(feature = "image")]
pub(super) fn image_target_key(source_key: &str) -> Option<String> {
    if source_key.ends_with(".num_batches_tracked") {
        return None;
    }
    let mut key = source_key.strip_prefix("image_encoder.model.")?.to_string();
    key = key.replace("patch_emb.", "patch_embed.backbone.");
    key = key.replace("block.conv", "conv");
    key = key.replace("block.norm", "bn");
    key = key.replace("post_transformer_norm.", "norm.");
    key = key.replace("pre_norm_mha.0", "norm1");
    key = key.replace("pre_norm_mha.1", "attn");
    key = key.replace("pre_norm_ffn.0", "norm2");
    key = key.replace("pre_norm_ffn.1", "mlp.fc1");
    key = key.replace("pre_norm_ffn.4", "mlp.fc2");
    key = key.replace("qkv_proj.", "qkv.");
    key = key.replace("out_proj.", "proj.");
    key = key.replace("transformer.", "blocks.");
    if key == "pos_embed.pos_embed.pos_embed" {
        key = "pos_embed".to_string();
    }
    if key == "classifier.proj" {
        key = "head.weight".to_string();
    }
    Some(key)
}
