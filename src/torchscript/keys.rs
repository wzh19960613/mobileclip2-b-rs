//! Fixed MobileCLIP2-b TorchScript constant-to-weight mapping.

use crate::config::{CONTEXT_LENGTH, EMBED_DIM, MLP_DIM, NUM_LAYERS};

const VOCAB_SIZE: usize = 49_408;

pub(crate) struct ConstantSpec {
    pub(crate) id: usize,
    pub(crate) key: String,
    pub(crate) shape: Vec<usize>,
    pub(crate) transpose: bool,
}

pub(crate) fn semantic_specs() -> Vec<ConstantSpec> {
    let mut specs = Vec::with_capacity(149);
    specs.push(spec(
        0,
        "token_embedding.weight",
        [VOCAB_SIZE, EMBED_DIM],
        false,
    ));
    specs.push(spec(
        1,
        "positional_embedding",
        [CONTEXT_LENGTH, EMBED_DIM],
        false,
    ));

    for layer in 0..NUM_LAYERS {
        let indices = layer_indices(layer);
        let prefix = format!("transformer.resblocks.{layer}");
        specs.push(spec(
            indices[0],
            format!("{prefix}.attn.in_proj.weight"),
            [EMBED_DIM, 3 * EMBED_DIM],
            true,
        ));
        specs.push(spec(
            indices[1],
            format!("{prefix}.attn.in_proj.bias"),
            [3 * EMBED_DIM],
            false,
        ));
        specs.push(spec(
            indices[2],
            format!("{prefix}.attn.out_proj.weight"),
            [EMBED_DIM, EMBED_DIM],
            true,
        ));
        specs.push(spec(
            indices[3],
            format!("{prefix}.attn.out_proj.bias"),
            [EMBED_DIM],
            false,
        ));
        specs.push(spec(
            indices[4],
            format!("{prefix}.ln_2.weight"),
            [EMBED_DIM],
            false,
        ));
        specs.push(spec(
            indices[5],
            format!("{prefix}.ln_2.bias"),
            [EMBED_DIM],
            false,
        ));
        specs.push(spec(
            indices[6],
            format!("{prefix}.mlp.c_fc.weight"),
            [EMBED_DIM, MLP_DIM],
            true,
        ));
        specs.push(spec(
            indices[7],
            format!("{prefix}.mlp.c_fc.bias"),
            [MLP_DIM],
            false,
        ));
        specs.push(spec(
            indices[8],
            format!("{prefix}.mlp.c_proj.weight"),
            [MLP_DIM, EMBED_DIM],
            true,
        ));
        specs.push(spec(
            indices[9],
            format!("{prefix}.mlp.c_proj.bias"),
            [EMBED_DIM],
            false,
        ));

        let (tail_weight, tail_bias) = if layer + 1 < NUM_LAYERS {
            (
                format!("transformer.resblocks.{}.ln_1.weight", layer + 1),
                format!("transformer.resblocks.{}.ln_1.bias", layer + 1),
            )
        } else {
            ("ln_post.weight".to_string(), "ln_post.bias".to_string())
        };
        specs.push(spec(indices[10], tail_weight, [EMBED_DIM], false));
        specs.push(spec(indices[11], tail_bias, [EMBED_DIM], false));
    }

    specs.push(spec(
        2,
        "transformer.resblocks.0.ln_1.weight",
        [EMBED_DIM],
        false,
    ));
    specs.push(spec(
        3,
        "transformer.resblocks.0.ln_1.bias",
        [EMBED_DIM],
        false,
    ));
    specs.push(spec(150, "text_projection", [EMBED_DIM, EMBED_DIM], false));
    specs
}

fn layer_indices(layer: usize) -> [usize; 12] {
    if layer == 0 {
        [5, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]
    } else {
        let start = 18 + (layer - 1) * 12;
        [
            start,
            start + 1,
            start + 2,
            start + 3,
            start + 4,
            start + 5,
            start + 6,
            start + 7,
            start + 8,
            start + 9,
            start + 10,
            start + 11,
        ]
    }
}

fn spec<const N: usize>(
    id: usize,
    key: impl Into<String>,
    shape: [usize; N],
    transpose: bool,
) -> ConstantSpec {
    ConstantSpec {
        id,
        key: key.into(),
        shape: shape.to_vec(),
        transpose,
    }
}
